"""Compensate weight compression with independent spatial embeddings.

Fit one layer at a time against its floating point teacher, using the
actual discrete inputs of the compressed prefix. The only examples are
random latent vectors and training descriptions. No portrait or teacher
image is read. All corrections fit in the original network and bytecode.

A is the one-hot matrix of *individual words*; A never contains a column
for an entire prompt. The design for a routed convolution is block sparse:
X has just one live block per example. For each spatial site p we have

  Xq[p] @ Wq.T + A @ Bq[p] ~= Xf[p] @ Wf.T + A @ Bf[p]

where W is shared across sites. Eliminate the unknown grid update Bq-Bf
with ridge regression in the word dimensions. After removing that part
only the residual covariance matters for the spatially shared filters.
"""
from dataclasses import dataclass
import torch
from data import training_labels
from network import noise_lut, shifted, NOISE_SCALE, NOISE_ZERO, CLIP, LEVELS, conditioned
from rounding import solve


@dataclass
class Moments:
    h: torch.Tensor
    cross: torch.Tensor
    qmean: torch.Tensor
    fmean: torch.Tensor
    which: torch.Tensor

    def correction(self, actual, source):
        # Recover the grid optimum for the integer filters *after*
        # rounding and pruning, including the calibration mean error.
        delta = self.fmean @ source.T - self.qmean @ actual.T
        return delta.transpose(1,2)


class Design:
    def __init__(self, d, sites, choices, which, device):
        self.d = d
        self.choices = choices
        self.which = which
        self.sites = sites if which is not None else 1
        k = len(which) if which is not None else 1
        def zeros(*shape):
            return torch.zeros(shape,dtype=torch.float64,device=device)
        self.zz = zeros(k,k)
        self.xt = zeros(choices,d,2*d)
        self.za = zeros(choices,k,self.sites,2*d)

    def add(self,q,f,words,route):
        # Q/F: batch,sites,channels. Accumulate compact sufficient
        # statistics. No (batch x sites x branches x d) array is needed.
        n,p,d = q.shape
        assert f.shape==q.shape and self.d==d
        pair = torch.cat((q,f),dim=2)
        if self.which is not None:
            a=words.index_select(1,self.which)
        else:
            a=pair.new_ones((n,1))
        self.zz.add_(a.T@a,alpha=1 if self.which is not None else p)
        for j in range(self.choices):
            if self.choices==1:
                v,y=pair,a
            else:
                idx=torch.where(route==j)[0]
                v=pair.index_select(0,idx)
                y=a.index_select(0,idx)
            t=v.reshape(-1,2*d)
            self.xt[j].add_(t[:,:d].T@t)
            if self.which is None:
                self.za[j,0,0].add_(t.sum(0))
            else:
                self.za[j].add_((y.T@v.reshape(len(y),p*2*d)).view_as(self.za[j]))

    def result(self, regularizer=0.008, ridge=0.024):
        # Solve in double precision on the CPU. In particular the
        # one-hot factors are linearly dependent because every group
        # has a sum equal to the all-ones vector.
        g=self.zz.cpu()
        k=len(g)
        v=self.za.cpu().permute(1,2,0,3).reshape(k,-1)
        g=g+torch.eye(k,dtype=g.dtype)*max(1.e-6,float(g.diag().mean())*regularizer)
        fit=torch.linalg.solve(g,v)
        def split(values):
            t=values.reshape(k,self.sites,self.choices,2*self.d)
            return [x.flatten(2).contiguous() for x in t.split(self.d,3)]
        q,f=split(fit)
        raw_q=split(v)[0].flatten(0,1)
        h,cross=[torch.block_diag(*t.unbind(0)) for t in self.xt.cpu().split(self.d,2)]
        h=h-raw_q.T@q.flatten(0,1)
        cross=cross-raw_q.T@f.flatten(0,1)
        h=(h+h.T)*.5
        # A ridge penalty on Wq-Wf keeps poorly observed directions
        # close to their original filters, instead of forcing them to 0.
        scale=h.diagonal().mean().clamp_min(1.e-6)
        h.diagonal().add_(scale*ridge)
        cross.diagonal().add_(scale*ridge)
        return Moments(h/scale,cross/scale,q,f,None if self.which is None else self.which.cpu())


@torch.no_grad()
def collect(teacher, student, stage, batches, batch=64):
    layer=teacher.layers[stage]
    quant=student.layers[stage+1]
    shape=teacher.shape
    device=quant.w.device
    labels = training_labels(shape.views,device,shape.extra)
    lut = noise_lut().float().to(device)
    which=None
    if layer.factors is not None:
        active=layer.factors.active
        which=(torch.arange(len(layer.factors.grid),device=device) if active is None
               else torch.where(active.flatten()!=0)[0])
    stats=Design(layer.d,layer.size**2,quant.branches,which,device)
    for _ in range(batches):
        z=lut[torch.randint(256,(batch,shape.z),device=device)]
        y=labels[torch.randint(len(labels),(batch,),device=device)]
        y=conditioned(y,z,shape.view_codes,NOISE_ZERO)
        f=teacher.stem((z-NOISE_ZERO)/NOISE_SCALE,y)
        q=student.layers[0](z,y)
        for j in range(stage):
            f=teacher.layers[j](f,y)
            q=student.layers[j+1](q,y)
        def repack(v):
            if layer.shift:
                v=shifted(v,layer.shift)
            return v.flatten(2).transpose(1,2)
        words=None
        if which is not None:
            words=z.new_zeros((len(y),len(layer.factors.grid)))
            words.scatter_(1,y+layer.factors.offsets,1.)
        stats.add(repack(q),repack(f)*(LEVELS/CLIP),words,y[:,quant.route])
    return stats.result()


def _compress(rows, gram, cross, d, retained, support):
    n,total = rows.shape
    branches = total//d
    # All patterns are padded to the largest active count in one branch,
    # avoiding huge dense inverses on routed layers already trained sparse.
    live = support.view(n,branches,d)
    m = max(1,int(live.sum(2).max()))
    keys = live.int().argsort(dim=2,descending=True,stable=True)[:,:,:m]
    keys = (keys+torch.arange(branches)[None,:,None]*d).flatten(1)
    mask = support.gather(1,keys)
    h = gram[keys[:,:,None], keys[:,None,:]]
    h.mul_(mask[:,None,:]&mask[:,:,None])
    h.diagonal(dim1=1,dim2=2).add_(~mask)
    rhs=(rows@cross.T).gather(1,keys)*mask
    inv=torch.cholesky_inverse(torch.linalg.cholesky(h))
    weights=torch.bmm(inv,rhs.unsqueeze(2)).squeeze(2)
    # Optimal compensation on the current support after deleting one
    # coefficient. Keep the same fan-in budget for *every* filter bank.
    ids=torch.arange(n)
    while True:
        more=mask.view(n,branches,m).sum(2)>retained
        if not more.any():
            break
        allowed=(more[:,:,None]&mask.view(n,branches,m)).flatten(1)
        score=weights.square()/inv.diagonal(dim1=1,dim2=2).clamp_min(1e-14)
        score[~allowed]=torch.inf
        k=score.argmin(1)
        valid=more.any(1)
        step=inv[ids,k].clone()
        denom=step[ids,k]
        assert (denom[valid]>0).all()
        step[~valid]=0
        factor=step/torch.where(valid,denom,1)[:,None]
        weights.sub_(factor*weights[ids,k,None])
        inv.baddbmm_(factor.unsqueeze(2),step.unsqueeze(1),alpha=-1.)
        mask[ids[valid],k[valid]]=False
    out=torch.zeros_like(rows)
    out.scatter_(1,keys,weights*mask)
    assert (out.reshape(n,branches,d).count_nonzero(2)<=retained).all()
    return out


def compress(rows, moments, d, retained, support=None):
    support=rows.abs()>1e-7 if support is None else support
    step=max(1,min(len(rows),3000000//rows.size(1)**2))
    return torch.cat([_compress(w,moments.h,moments.cross,d,retained,s)
                      for w,s in zip(rows.split(step),support.split(step))])


@torch.no_grad()
def optimize(layer, stats, cost, rate, margin, *, shift=0, solution=None):
    assert not layer.stem and layer.levels==LEVELS and 0<=rate<1
    n,branches,d=layer.w.shape
    original=layer.w.double().cpu().reshape(n,-1)
    initial=layer.b.detach().clone()
    retained=d-int(d*rate)
    fit=compress(original,stats,d,retained) if solution is None else solution
    assert torch.isfinite(fit).all()
    def install(w):
        layer.w.copy_(w.reshape(n,branches,d).to(layer.w))
        change=stats.correction(w,original).to(initial)
        layer.b.copy_(initial)
        if stats.which is None:
            layer.b.add_(change)
        else:
            layer.b.index_add_(0,stats.which.to(initial.device),change)
    install(fit)
    layer.k.fill_(9)
    layer.certify(margin)
    layer.k.sub_(shift).clamp_min_(0)
    for _ in range(11):
        k=layer.k.clone()
        scale=torch.exp2(k.double().cpu())[:,None]
        q=solve((fit*scale).numpy(),stats.h.numpy(),cost,width=d)
        matrix=torch.as_tensor(q,dtype=fit.dtype)/scale
        install(matrix)
        layer.certify()
        if torch.equal(k,layer.k):
            break
    else:
        raise ValueError("unstable exponent in residual fit")
    assert torch.isfinite(layer.b).all()
    # Reject an accidental reactivation of a previously pruned edge.
    assert (matrix[original.abs()<=1e-7]==0).all()
    return dict(layer=layer.name, branches=branches, inputs=d, maximum=retained,
                before=int((original.abs()>1e-7).sum()), after=int(matrix.count_nonzero()),
                meanCorrection=round(float((layer.b-initial).abs().mean()),6),
                minK=int(k.min()),maxK=int(k.max()))


@torch.no_grad()
def allocate(layer, stats, cost, rate, margin, budget, importance=None):
    """Compare supports at a common response error in the hidden space.

    The constrained least-squares fit on the full original support is a
    common origin. All trials are on subsets of that support. Thus their
    excess squared response errors are just ||W-W*||^2 in the residual
    Gram matrix. The final decision also includes the proven clamp cost.
    """
    from budget import choose, row_cost
    from quantize import bounds
    n,branches,d=layer.w.shape
    assert budget>=0 and branches==1 and layer.route<0
    original=layer.w.clone()
    initial=layer.b.clone()
    source=original[:,0].double().cpu()
    best=compress(source,stats,d,d)
    full=int((source.abs()>1.e-7).sum(1).max())
    target=min(d-int(d*rate),full)
    assert target>0
    widths=[target,full]+[min(full,max(1,round(target*a))) for a in (1.12,.88,.73,.55)]
    trials=[]
    for width in dict.fromkeys(widths):
        solution=best if width==full else compress(source,stats,d,width)
        # Use a half-integer to avoid numeric ambiguity at int(rate*d).
        fraction=(d-width+.5)/d
        for shift,penalty in ((0,cost),(0,0.),(0,cost*3.5),(1,cost*.3),(2,0.)):
            layer.w.copy_(original)
            layer.b.copy_(initial)
            optimize(layer,stats,penalty,fraction,margin,shift=shift,solution=solution)
            terms,bias,_=layer.discrete()
            lo,hi,*_ = bounds(terms,bias)
            v=layer.w[:,0].double().cpu()
            gas=row_cost(terms[:,0].long(),lo,hi,layer.k.long(),LEVELS)
            q=v-best
            error=((q@stats.h)*q).sum(1).clamp_min(0)
            trials.append((error,gas.cpu(),layer.k.cpu().clone(),v))
    loss,gas,k,w=[torch.stack(t) for t in zip(*trials)]
    if importance is not None:
        assert importance.shape==(n,) and importance.min()>0
        loss=loss*importance[None]
    # Keep outliers under control even if a single filter could buy
    # a large reduction in instructions with the entire layer's budget.
    least=loss.amin(0)
    room=(loss[0]-least).clamp_min(0)
    caps=least+(2.5*room+room.mean())*max(1.,budget)
    loss[loss>caps]=torch.inf
    keys=choose(loss,gas,float(room.sum())*budget)
    ix=torch.arange(n)
    matrix=w[keys,ix]
    layer.w[:,0].copy_(matrix)
    layer.k.copy_(k[keys,ix])
    change=stats.correction(matrix,source).to(initial)
    layer.b.copy_(initial)
    if stats.which is None:
        layer.b.add_(change)
    else:
        layer.b.index_add_(0,stats.which.to(initial.device),change)
    layer.certify()
    assert torch.equal(layer.k.cpu(),k[keys,ix])
    assert not matrix[source.abs()<=1.e-7].any()
    return dict(layer=layer.name,branches=1,inputs=d,maximum=int(matrix.count_nonzero(1).max()),
                before=int((source.abs()>1.e-7).sum()),after=int(matrix.count_nonzero()),
                meanCorrection=round(float((layer.b-initial).abs().mean()),6),
                minK=int(layer.k.min()),maxK=int(layer.k.max()),candidates=len(trials),
                reference=int(gas[0].sum()),estimate=int(gas[keys,ix].sum()),
                initialError=float(loss[0].sum()),selectedError=float(loss[keys,ix].sum()))


def calibrate_filters(teacher, student, rates, cost, margin, batches, pack=None, row_budget=None, impact=0.):
    assert teacher.shape.views and len(rates)==len(teacher.layers)-1
    assert batches>0 and cost>=0
    reports=[]
    weights=[None]*len(rates)
    if impact:
        from impact import estimate
        assert 0<impact<=1 and row_budget is not None
        weights=[1-impact+impact*v for v in estimate(teacher)]
    if pack is not None:
        pack(student.layers[0])
    for i,rate in enumerate(rates):
        stats=collect(teacher,student,i,batches)
        if row_budget is not None:
            row=allocate(student.layers[i+1],stats,cost,rate,margin,row_budget,weights[i])
        else:
            row=optimize(student.layers[i+1],stats,cost,rate,margin)
        print("residual fit",row,flush=True)
        reports.append(row)
        if pack is not None:
            # Re-fit the next convolution against the actual byte-quantized
            # input, including any residual from the current word grid.
            pack(student.layers[i+1])
    return reports
