"""Measure how much a new latent changes the geometry of the face.

Compute distances between the eyes, their midpoint and the signed tilt
on a 128px canvas. Use only plausible detections. This is a diagnostic,
not ground truth. No test example affects model selection.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from data import extended_dataset, label_view
from evaluate import expand, model_of, stats
from landmarks import load_locator
from pairs import partners
from vocabulary import CACHE


def locate(locator, x):
    if x.size(-1)!=128:
        x=F.interpolate(x.float(),size=128,mode="bicubic",antialias=True).clamp(-1.,1.)
    xy,conf=locator.locate(x)
    delta=xy[:,1]-xy[:,0]
    center=xy.mean(1)
    length=delta.norm(dim=1)
    roll=delta[:,1].atan2(delta[:,0])*(180/np.pi)
    good=(conf.amin(1)>.65)&(length>=14)&(length<=48)&(roll.abs()<45)
    return torch.cat((center,length[:,None],roll[:,None]),1),good


def distances(a,b):
    v=(a[0]-b[0]).abs()
    return torch.cat((v,v[:,:2].norm(dim=1,keepdim=True)),1),a[1]&b[1]


def summarize(frames):
    x=torch.cat([p[0] for p in frames])
    keep=torch.cat([p[1] for p in frames])
    labels=["horizontal","vertical","separation","tiltDegrees","midpoint"]
    return dict(pairs=len(x),accepted=int(keep.sum()),**{
        key:stats(column) for key,column in zip(labels,x[keep].T)
    })


def dataset_pairs(data,count,device):
    x,y,v,digest=data
    other=partners(data)[:,0].cpu()
    ids=torch.where(torch.arange(len(x))<other)[0].numpy()
    assert len(ids)==len(x)//2
    rng=np.random.default_rng(81273)
    a=rng.permutation(ids)[:count]
    b=other[a].numpy()
    flip=torch.tensor(rng.integers(2,size=len(a)),device=device,dtype=torch.bool)
    labels=y[a].to(device)
    y=torch.cat([labels[:,:3],label_view(v[a].to(device),flip)[:,None],labels[:,3:]],1)
    return a,b,flip,y


@torch.inference_mode()
def main(args):
    device=args.device
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    locator=load_locator(device)
    data=extended_dataset(device="cpu",size=128)
    a,b,flip,labels=dataset_pairs(data,args.count,device)
    def observe(frame):
        return locate(locator,frame.float()/127.5-1)
    def report(name,row):
        print(name,row["accepted"],"of",row["pairs"],*(key+":"+str(value["mean"])
              for key,value in row.items() if isinstance(value,dict)),flush=True)
    actual=[]
    for j in range(0,len(a),64):
        sel=slice(j,j+64)
        def real(k):
            x=data[0][k[sel]].to(device)
            return observe(torch.where(flip[sel,None,None,None],x.flip(3),x))
        actual.append(distances(real(a),real(b)))
    teacher=summarize(actual)
    report("teacher",teacher)
    for fn in args.source:
        net=model_of(fn,device)
        generated=[]
        first=881700000
        for j in range(0,len(labels),64):
            y=labels[j:j+64]
            seq=np.arange(j,j+len(y),dtype=np.uint64)
            def render(k):
                z=expand(first+2*seq+k,net.dim,device)
                return observe(net(z,y))
            generated.append(distances(render(0),render(1)))
        row=summarize(generated)
        root=CACHE/"eval"/(fn.parent.name+"-"+fn.stem)
        root.mkdir(exist_ok=True,parents=True)
        report(root.name,row)
        stats_out=dict(model=net.sha,locatorDataset=locator.digest,data=data[-1],firstSeed=first,
                       teacher=teacher,network=row)
        (root/"geometry.json").write_text(json.dumps(stats_out,indent=2)+"\n")


if __name__=="__main__":
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("source",nargs="+",type=Path)
    parser.add_argument("--count",type=int,default=10752)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    main(parser.parse_args())
