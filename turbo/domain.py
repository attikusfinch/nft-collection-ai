"""Exhaustive bounds for the spatial arithmetic of the unrestricted Prism model.

This is inference only. No gradient steps and no sampling. Products of six-bit
integers and sums of at most 256 such products are exactly representable with
TF32 inputs and FP32 accumulators. Quantize with signed integer arithmetic.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHAPES = [(64,128,1),(128,128,1),(128,128,4),(256,1024,4),(256,128,4),(128,64,4)]


def parse(bank, mode, group, device):
    buf = (ROOT / 'prism' / bank / 'model.bin').read_bytes()
    offset = 2272 + mode * ((len(buf)-2272)//2)
    layers = []

    def get(dtype,n):
        nonlocal offset
        a = np.frombuffer(buf, dtype, n, offset).copy()
        offset += a.nbytes
        return a

    for d,n,ng in SHAPES:
        g = group if ng>1 else 0
        w = get('i1',ng*n*d).reshape(ng,n,d)[g]
        s = get('<u4',ng*n).reshape(ng,n)[g]
        b = get('<i8',ng*n).reshape(ng,n)[g]
        assert np.abs(w.astype(np.int64)).max() <= 32
        mx = np.maximum(0,w).sum(1)*63
        mn = np.minimum(0,w).sum(1)*63
        assert np.abs(np.r_[mx*s, mn*s, mx*s+b, mn*s+b, b]).max() < 2**31
        layers.append((torch.tensor(w,device=device,dtype=torch.float32).T,
                       torch.tensor(s.astype(np.int32),device=device),
                       torch.tensor(b.astype(np.int32),device=device)))
    return layers, torch.tensor(np.frombuffer(buf,'u1',2272).copy(),dtype=torch.float32,device=device)


def neighbors(n,device):
    v=[]
    for y in range(n):
        for x in range(n):
            other = lambda a: min(n-1,a+1) if n==4 else max(0,a-1)
            v += [y*n+x, y*n+other(x), other(y)*n+x, other(y)*n+other(x)]
    return torch.tensor(v,device=device)


def prior(k,header):
    seed = torch.arange(32768,device=header.device,dtype=torch.int64) + 32768*k
    x=[]
    for _ in range(32):
        seed = (1664525*seed+1013904223)&0xffffffff
        x.append(header[seed >> 24])
    return torch.stack(x,dim=-1)


@torch.inference_mode()
def certify(bank,mode,group,batch,device,crosscheck):
    layers,header=parse(bank,mode,group,device)
    k = int(bank=='b')
    noise=prior(k,header)
    n4,n8 = (neighbors(n,device) for n in (4,8))
    low=[torch.full((n,),2**30,device=device,dtype=torch.int32) for n in (128,1024,128,64)]
    high=[-x for x in low]

    def apply(x,j):
        w,s,b=layers[j]
        dot=(x@w).to(torch.int32)
        if j>=2:
            # The last 32 context features are constant. Fold them into
            # the biases of both dense layers, keeping 96 and 224 inputs.
            if j in (2,3):
                folded = (32 * w[96:128].sum(0)).int()
                active = dot - folded
            else:
                active = dot
            low[j-2]=torch.minimum(low[j-2],active.amin(0))
            high[j-2]=torch.maximum(high[j-2],active.amax(0))
        return ((dot*s+b)>>18).clamp_(0,63).float()

    total=0
    verified=0
    for o in range(15*group,15*(group+1)):
        t=o if o<15 else o+3
        if crosscheck:
            cache=np.fromfile(HERE / 'tmp' / f'grid-{o}.bin',dtype=np.uint8).reshape(64,7176)
            seeds=json.loads((ROOT / 'prism' / 'queue.json').read_text())[o]
        for style in range(4):
            noise[:,0]=(style&1)*63
            noise[:,1]=(style>>1)*63
            for start in range(0,32768,batch):
                z=noise[start:start+batch]
                n=len(z)
                x=torch.cat((z,header[256+32*t:288+32*t].expand(n,-1)),dim=-1)
                x=apply(apply(x,0),1)
                g4=apply(torch.cat((x,apply(x,2)),dim=-1),3).reshape(n,16,64)
                g8=apply(g4.index_select(1,n4).reshape(-1,256),4)
                g8=g8.reshape(n,4,4,2,2,32).transpose(2,3).reshape(n,64,32)
                g16=apply(g8.index_select(1,n8).reshape(-1,128),5)
                if crosscheck:
                    base=start+32768*k+65536*style+262144*mode
                    ids=[i for i,s in enumerate(seeds) if base<=s<base+n]
                    if ids:
                        pick=[seeds[i]-base for i in ids]
                        cmp16=g16.view(n,64,4,16)[pick].flip(2).reshape(-1,8,8,2,2,16)
                        cmp16=cmp16.transpose(2,3).reshape(-1,4096)
                        actual=torch.cat([g4[pick].flatten(1),g8[pick].flatten(1),cmp16],dim=1)
                        np.testing.assert_array_equal(actual.byte().cpu().numpy(),cache[ids,:7168])
                        verified+=len(ids)
                total+=n
    assert total==15*4*32768
    if crosscheck: assert verified==240
    result={'bank':bank,'mode':mode,'group':group,'seeds':total,'checked':verified}
    for j,name in enumerate(['pose','project','up4','up8']):
        result[name]=[int(low[j].min()),int(high[j].max())]
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=8192)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--crosscheck',action='store_true')
    ap.add_argument('--output',type=Path,default=HERE/'tmp'/'domain.json')
    args=ap.parse_args()
    if args.device=='cuda':
        torch.backends.cuda.matmul.fp32_precision='tf32'
    start=time.perf_counter()
    hashes={b:hashlib.sha256((ROOT/'prism'/b/'model.bin').read_bytes()).hexdigest() for b in 'ab'}
    rows=[]
    for bank in 'ab':
        for mode in [0,1]:
            for group in range(4):
                r=certify(bank,mode,group,args.batch,args.device,args.crosscheck)
                rows.append(r)
                print(bank,mode,group,'grids',sum(x['seeds'] for x in rows),
                      'pose/project/up4/up8',[tuple(r[n]) for n in ('pose','project','up4','up8')],
                      'seconds',round(time.perf_counter()-start,1),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'sha256':hashes,'bounds':rows},separators=(',',':'))+'\n')
    if args.crosscheck:
        saved = json.loads((HERE / "domain.json").read_text())
        assert saved == {"sha256": hashes, "bounds": rows}
    print('Total',sum(r['seeds'] for r in rows),'cross-checked',sum(r['checked'] for r in rows))


if __name__=='__main__':
    main()
