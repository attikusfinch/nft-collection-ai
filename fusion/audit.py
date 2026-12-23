"""Controlled interventions for integer generator releases.

No prompts appear in the training data if they use a withheld pair. A
change in seed bytes alone is not evidence of visible variety. Compare
the generative noise against two distinct teacher draws of the same request
at a coarse scale and in luminance-gradient space in the face region.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import dataset, extended_dataset, label_view, panel, training_labels
from evaluate import model_of, expand, make_inputs, stats
from judge import recognize, load_judge
from network import dimensions
from vocabulary import CACHE, holdout

NAMES = ("coat", "accessory", "setting", "view", "neckwear", "style")


def render(net, y, seeds):
    z = expand(seeds, net.dim, y.device)
    return torch.cat([net(a,b) for a,b in zip(z.split(64), y.split(64))])


def structure(x):
    # Eight unsigned orientation bins, spatial pooling over 4x4 cells.
    # Measure edge layout after smoothing out single pixel changes.
    y = x[:,0:1]*0.299 + x[:,1:2]*0.587 + x[:,2:3]*0.114
    y = F.avg_pool2d(y, 3, stride=1)
    dx = y[:,:,1:-1,2:]-y[:,:,1:-1,:-2]
    dy = y[:,:,2:,1:-1]-y[:,:,:-2,1:-1]
    u = torch.arange(8, device=y.device).view(1,-1,1,1)*(math.pi/8)
    magnitude = (dx.square()+dy.square()+1e-6).sqrt()
    weight = ((dx*torch.cos(u)+dy*torch.sin(u))/magnitude).abs().pow(8)
    hist = F.avg_pool2d(weight*magnitude, 4)
    return F.normalize(hist[:,:,3:12,3:12].flatten(1), dim=1)


def distances(x,y):
    x,y = x.float(),y.float()
    if x.size(3)!=64:
        x=F.interpolate(x,size=64,mode="bicubic",antialias=True).clamp(0,255)
        y=F.interpolate(y,size=64,mode="bicubic",antialias=True).clamp(0,255)
    d = (x-y).abs()
    coarse = (F.avg_pool2d(x,4)-F.avg_pool2d(y,4)).abs()
    return torch.stack((d.mean((1,2,3)),coarse.mean((1,2,3)),
                        d[:,:,14:50,14:50].mean((1,2,3)),
                        1-(structure(x)*structure(y)).sum(1)),1)


def summary(v):
    fields = ("meanAbsRGB", "meanAbs16x16", "meanAbsCenter", "centerHogCosineDistance")
    return dict(n=len(v),**{name:stats(row) for name,row in zip(fields,v.T)})


def diversity(net, device, expected):
    if net.extra:
        frames, y, view, digest = extended_dataset(device=device,size=min(128,net.size))
    else:
        frames, y, view, digest = dataset(36, device=device,size=net.size)
    assert expected==digest
    # Pick first two distinct teacher seeds of each request. The right
    # view uses reflections of the left-view pair, as during training.
    groups={}
    for i, (labels,v) in enumerate(zip(y.tolist(),view.tolist())):
        key = (*labels[:3], (0,1,3,4)[v], *labels[3:])
        groups.setdefault(key, []).append(i)
    ids, flips = [], []
    prompts = training_labels(True,device,net.extra)
    for row in prompts.tolist():
        flip = row[3]==2
        if flip:
            row[3]=1
        a,b = groups[tuple(row)][:2]
        assert a!=b
        ids.append([a,b])
        flips.append(flip)
    ids = torch.tensor(ids, device=device)
    flips = torch.tensor(flips, device=device).view(-1,1,1,1)
    teacher,generated = [], []
    for start in range(0,len(prompts),128):
        sl = slice(start,start+128)
        def take(i):
            t = frames[ids[sl,i]]
            return torch.where(flips[sl],t.flip(3),t)
        teacher.append(distances(take(0),take(1)))
        y = prompts[sl]
        seq = np.arange(start,start+len(y),dtype=np.uint64)
        a,b = (render(net,y,881000000+2*seq+k) for k in range(2))
        generated.append(distances(a,b))
    return dict(teacher=summary(torch.cat(teacher)),network=summary(torch.cat(generated)))


def predictions(scores,sizes):
    return torch.stack([k.argmax(1) for k in scores[:,:sum(sizes)].split(sizes,1)],1)


def measure(p, q, a, b, k):
    other=[j for j in range(p.shape[1]) if j!=k]
    initial=p[:,k].eq(a[:,k])
    final=q[:,k].eq(b[:,k])
    # For every attribute record how many baseline-correct readings
    # remained correct after changing a different word.
    stable=(p[:,other]==a[:,other])
    preserved=(stable & (q[:,other]==b[:,other]))
    return dict(n=len(a),first=int(initial.sum()),second=int(final.sum()),
                both=int((initial&final).sum()),otherNames=[NAMES[i] for i in other],
                otherFirst=stable.sum(0).tolist(),otherKept=preserved.sum(0).tolist())


def interventions(net,judge,clip,device,held,count,root):
    sizes = dimensions(True,net.extra)
    y, _ = make_inputs(True, held, 1, device, net.extra)
    ids=np.random.default_rng(377231+int(held)).permutation(len(y))[:count].copy()
    y=y[ids]
    seeds=np.arange(len(y),dtype=np.uint64)+890000000+int(held)*100000
    x=render(net,y,seeds)
    def classify(x):
        pred={"judge":predictions(recognize(judge,x),sizes)}
        if clip is not None:
            pred["clip"]=predictions(clip.scores(x),sizes)
        return pred
    original=classify(x)
    collected={}
    panels=[x[:8]]
    for j, n in enumerate(sizes):
        if held and j not in (1,2):
            continue
        other=y.clone()
        other[:,j]=(other[:,j]+1)%n
        if not held and j in (1,2):
            conflict=(other[:,2]==(3*other[:,1]+2)%8)
            other[conflict,j]=(other[conflict,j]+1)%n
        assert not any(holdout(row[1],row[2]) for row in other.tolist())
        assert ((other!=y).sum(1)==1).all()
        z=render(net,other,seeds)
        pred=classify(z)
        panels.append(z[:8])
        record={"change":summary(torch.cat([distances(u,v) for u,v in zip(x.split(128),z.split(128))]))}
        # For held-out pairs, start from the ordinary prompt, then ask for
        # the missing combination using the identical latent.
        for key,p in original.items():
            record[key]=measure(pred[key],p,other,y,j) if held else measure(p,pred[key],y,other,j)
        collected[NAMES[j]]=record
        print("held" if held else "seen",NAMES[j],"both",
              [record[k]["both"] for k in original],"of",len(y),flush=True)
    name="held" if held else "seen"
    panel(torch.cat(panels).float()/127.5-1, 8, root/("change-"+name+".png"),scale=1 if net.size==256 else 2)
    return collected


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device = args.device
    net = model_of(args.source,device)
    assert net.views
    judge,digest = load_judge(device,CACHE/("judge-extra.pt" if net.extra else "judge.pt"))
    root = CACHE/"eval"/(args.source.parent.name+"-"+args.source.stem)
    root.mkdir(exist_ok=True,parents=True)
    result={"model":net.sha,"trainingDigest":digest,"seed":diversity(net,device,digest)}
    for field,vals in result["seed"].items():
        print(field,*[k["mean"] for k in vals.values() if isinstance(k,dict)],flush=True)
    clip=None
    if args.clip:
        from independent import Clip
        clip=Clip(device)
    result["seen"]=interventions(net,judge,clip,device,False,args.count,root)
    if args.held:
        result["held"]=interventions(net,judge,clip,device,True,args.count,root)
    (root/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("--clip",action="store_true")
    ap.add_argument("--held",action="store_true")
    ap.add_argument("--count",type=int,default=640)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    main(ap.parse_args())
