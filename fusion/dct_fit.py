"""Cost-aware integer fitting for a generated JPEG projection.

Build a bank of possible rows, with different fan-ins, integer exponents
and shared multipliers. Compare the *rounded, clipped* coefficients of
each candidate with the floating-point parent on calibration features.
Use the JPEG quantizers to price coefficient error in approximate pixel
units. The solver runs once during export. Neither calibration features
nor decisions depending on a particular prompt enter TVM.
"""

import numpy as np
import torch

from budget import choose, row_cost
from data import training_labels
from network import NOISE_SCALE, NOISE_ZERO, noise_lut, shifted, conditioned
from refit import collect, compress
from rounding import solve
from spectral import layout


@torch.no_grad()
def examples(teacher, student, count=128):
    device = student.layers[0].w.device
    labels = training_labels(teacher.shape.views, device, teacher.shape.extra)
    table = noise_lut().float().to(device)
    inputs, expected = [], []
    last = teacher.layers[-1]
    for start in range(0, count, 32):
        n = min(count-start, 32)
        z = table[torch.randint(256,(n,student.z),device=device)]
        y = labels[torch.randint(len(labels),(n,),device=device)]
        y = conditioned(y,z,teacher.shape.view_codes,NOISE_ZERO)
        f = teacher.stem((z-NOISE_ZERO)/NOISE_SCALE,y)
        a = student.layers[0](z,y)
        for ref,quant in zip(teacher.layers[:-1],student.layers[1:-1]):
            f,a = ref(f,y),quant(a,y)
        f,a = shifted(f,last.shift),shifted(a,last.shift)
        ref = (last.mix(f)*last.gain[None,:,None,None]).clamp(-64,63).round()+64
        # Limit the sample to 256 blocks per image on both canvas sizes.
        # Each image uses a separate subset of positions, including borders.
        ix = torch.randint(last.size**2,(n,256),device=device)
        def gather(x):
            v=x.flatten(2).transpose(1,2)
            return v[torch.arange(n,device=device)[:,None],ix].flatten(0,1).cpu()
        inputs.append(gather(a))
        expected.append(gather(ref))
    return torch.cat(inputs),torch.cat(expected)


def estimate(terms,bias,exponent):
    """Per-row TVM approximation. The release quote always uses real TVM."""
    low = bias + 63*terms.clamp_max(0).sum(1)
    high = bias + 63*terms.clamp_min(0).sum(1)
    safe = (low>=-32768)&(high<=32767)&(terms.abs().amax(1)<=127)
    return safe,row_cost(terms,low,high,exponent,127)


@torch.no_grad()
def optimize(teacher, student, batches, budget, count=128):
    layer = student.layers[-1]
    assert layer.spectrum and layer.levels==127 and not layer.has_words
    assert budget>=0 and batches>0
    n,branches,d = layer.w.shape
    assert branches==1
    stats = collect(teacher,student,len(teacher.layers)-1,batches)
    x,ref = examples(teacher, student, count)
    old,b,_ = layer.discrete()
    base = layer.w[:,0].double().cpu()
    intercept = layer.b.flatten().double().cpu()
    qweight = torch.tensor([q*q*(1.,1.09,.83)[c]*(1+.012*f)
                            for c,f,q in layout(layer.spectrum)],dtype=torch.float64)
    candidates = []
    def add(terms,bq,k):
        safe,gas = estimate(terms,bq,k)
        # Never replace an active output with a constant colour plane.
        safe &= ((terms!=0).any(1)|(old[:,0].cpu()==0).all(1))
        candidates.append((terms,bq,k,safe,gas))
    add(old[:,0].cpu().long(),b[0,:,0].cpu().long(),layer.k.cpu().long())
    full = int((base.abs()>1.e-7).sum(1).max())
    assert full>0
    fan_ins = sorted({full,max(1,round(full*.82)),max(1,round(full*.63)),
                      max(1,round(full*.45)),max(1,round(full*.27)),max(1,round(full*.16))},reverse=True)
    for width in fan_ins:
        fit = compress(base,stats,d,width)
        top = (127/fit.abs().amax(1).clamp_min(1.e-10)).log2().floor().long().clamp(0,8)
        for shift in (0,1,2,3):
            k = (top-shift).clamp_min(0)
            scale = 2**k
            value = fit*scale[:,None]
            if value.abs().max()>127.5:
                continue
            for penalty in (0.,1.5,6.,24.):
                q = solve(value.numpy(),stats.h.numpy(),penalty,rounds=6)
                terms = torch.from_numpy(np.asarray(q)).long()
                matrix = terms/scale[:,None].double()
                bias = intercept+stats.correction(matrix,base).flatten()
                add(terms,((bias+.5)*scale).round().long(),k)
    terms,bq,k,safe,gas = [torch.stack(field) for field in zip(*candidates)]
    assert safe[0].all()
    loss = []
    # These are exact integer dot products in fp32. Clamp and floor just as
    # in the packed kernel. Only the subsequent quality measure is inexact.
    for a,bias,exp in zip(terms.split(8),bq.split(8),k.split(8)):
        raw = x@a.flatten(0,1).T.float()
        raw = raw.view(len(x),-1,n)+bias
        estimate_y = (raw/torch.exp2(exp.float())).floor().clamp(0,127)
        mse = (estimate_y-ref[:,None]).square().mean(0).double()
        loss.append(mse*qweight/64)
    risk = torch.cat(loss)
    risk[~safe] = torch.inf
    best = choose(risk,gas,budget**2)
    ix = torch.arange(n)
    selected = terms[best,ix]
    chosen = k[best,ix]
    offset = bq[best,ix]
    scale = torch.exp2(chosen.float())
    layer.k.copy_(chosen)
    layer.w[:,0].copy_(selected/scale[:,None])
    layer.b[0,:,0].copy_(offset/scale-.5)
    layer.certify()
    check,bc,_ = layer.discrete()
    assert torch.equal(layer.k.cpu(),chosen)
    assert torch.equal(check[:,0].cpu(),selected)
    assert torch.equal(bc[0,:,0].cpu(),offset)
    return dict(candidates=len(candidates), blocks=len(x), allowance=budget,
                costBefore=int(gas[0].sum()),costAfter=int(gas[best,ix].sum()),
                rmsBefore=float(risk[0].sum().sqrt()),rmsMinimum=float(risk.amin(0).sum().sqrt()),
                rmsAfter=float(risk[best,ix].sum().sqrt()),
                initialTaps=int(old.count_nonzero()),taps=int(selected.count_nonzero()),
                exponents=chosen.tolist())
