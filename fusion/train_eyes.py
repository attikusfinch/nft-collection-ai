"""Train a small eye locator on hand-marked teacher outputs from round 0.

Each row in eyes.json is [x1,y1,x2,y2] in pixels, ordered from the left.
The outer dimension is 4*style + neckwear and the middle dimension is
the first 24 rows in the deterministic permutation of round zero.
The last four images of every cohort are kept for detector validation.
With --muzzle, the same rows in muzzles.json specify the centre of the
nose pad and the junction of the mouth below it. Their horizontal order
does not change on reflection. Marks are approximate at 128px.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw

from data import dataset
from landmarks import Locator
from train import initialize, save_atomic
from vocabulary import CACHE


def annotations(device, groups, muzzle=False):
    marks = json.loads(Path(__file__).with_name("eyes.json").read_text())
    if not groups:
        groups = len(marks)
    assert 1 <= groups <= len(marks) <= 12
    frames = []
    digest = sha256()
    for i, row in enumerate(marks[:groups]):
        assert len(row)==24
        images,_,_,d = dataset(1,device=device,size=128,neck=i%4,style=i//4)
        frames.append(images[:24].contiguous())
        digest.update(bytes.fromhex(d))
        digest.update(np.array(row,"<i2").tobytes())
    xy = torch.tensor(marks[:groups],device=device,dtype=torch.float32).reshape(-1,2,2)
    assert (xy[:,1,0]-xy[:,0,0]>8).all() and xy.min()>5 and xy.max()<122
    if muzzle:
        nose = json.loads(Path(__file__).with_name("muzzles.json").read_text())
        assert len(nose)==len(marks) and all(len(v)==24 for v in nose)
        digest.update(np.asarray(nose[:groups],"<f4").tobytes())
        q = torch.tensor(nose[:groups],device=device,dtype=xy.dtype).reshape(-1,2,2)
        assert (q[:,1,1] > q[:,0,1]).all() and q.min()>5 and q.max()<122
        xy = torch.cat((xy,q),1)
    images = torch.cat(frames).float()/127.5-1
    test = torch.arange(len(images),device=device).remainder(24)>=20
    return images[~test],xy[~test],images[test],xy[test],digest.hexdigest()


def transform(x, points):
    n = len(x)
    axis = torch.arange(128,device=x.device)-63.5
    v,u = torch.meshgrid(axis,axis,indexing="ij")
    pixels = torch.stack((u,v),-1).reshape(1,-1,2)
    rand = lambda *shape: torch.rand(n,*shape,device=x.device)*2-1
    angle = rand()*0.26
    c,s = angle.cos(),angle.sin()
    scale = 1+rand(1,1)*0.14
    mat = torch.stack((c,s,-s,c),1).view(n,2,2)
    shift = rand(1,2)*9
    source = ((pixels-shift)/scale) @ mat.transpose(-1,-2)
    grid = (source/64).reshape(n,128,128,2)
    img = F.grid_sample(x,grid,padding_mode="reflection",align_corners=False)
    pos = (points-63.5) @ mat * scale + 63.5 + shift
    mirror = rand(1,1)<0
    img = torch.where(mirror[:,:,:,None],img.flip(3),img)
    flipped = torch.cat((pos[:,:2].flip(1),pos[:,2:]),1)
    flipped[:,:,0] = 127-flipped[:,:,0]
    pos = torch.where(mirror,flipped,pos)
    # Slight defocus, hue, compression-like resolution changes and noise.
    blur = F.interpolate(F.avg_pool2d(img,2),scale_factor=2,mode="bilinear",align_corners=False)
    img = torch.lerp(img,blur,rand(1,1,1)*0.45+0.45)
    img = img*(1+rand(1,1,1)*0.22)+rand(3,1,1)*0.15
    img += torch.randn_like(img)*rand(1,1,1)*0.12
    return img.clamp(-1,1).contiguous(memory_format=torch.channels_last),pos


@torch.no_grad()
def preview(x,truth,p,filename):
    cols = 8
    out = Image.new("RGB",(128*cols,128*math.ceil(len(x)/cols)))
    for i,frame in enumerate(x):
        img = Image.fromarray(((frame+1)*127.5).round().byte().permute(1,2,0).cpu().numpy())
        draw = ImageDraw.Draw(img)
        for target,color,r in ((truth[i],"#ffff00",5),(p[i],"#00ffff",3)):
            for a,b in target.tolist():
                draw.ellipse((a-r,b-r,a+r,b+r),outline=color)
        out.paste(img,(128*(i%cols),128*(i//cols)))
    out.save(filename)


def train(args):
    initialize(12712,args.device)
    if args.device=="cpu":
        torch.set_num_threads(args.threads)
    x,y,test,truth,digest = annotations(args.device,args.groups,args.muzzle)
    print("annotations",len(x),"validation",len(test),digest,flush=True)
    net = Locator(y.size(1)).to(args.device,memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=0.0025,fused=args.device=="cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,0.00006)
    start = time.monotonic()
    for step in range(1,args.steps+1):
        ids = torch.randint(len(x),(args.batch,),device=args.device)
        images,pos = transform(x[ids],y[ids])
        logits = net(images)
        target = net.targets(pos)
        loss = F.kl_div(logits.log_softmax(2),target,reduction="batchmean")/y.size(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step%200==0 or step==args.steps or step==1:
            net.eval()
            with torch.no_grad():
                p,conf = net.locate(test)
                err = torch.linalg.vector_norm(p-truth,dim=-1)
                if args.muzzle:
                    print("per landmark p50, p95",err.quantile(.5,0).tolist(),err.quantile(.95,0).tolist(),flush=True)
                print(step, "loss",round(float(loss.detach()),4),"error px p50 p95 max",
                      *[round(float(t),2) for t in (err.median(),err.quantile(0.95),err.max())],
                      "within 3px",int((err<=3).sum()),"of",err.numel(),
                      "confidence",round(float(conf.mean()),4),
                      "elapsed",round(time.monotonic()-start,1),flush=True)
            net.train()
    root = CACHE/args.name
    preview(test,truth,p,root.with_suffix(".png"))
    save_atomic({"model":net.state_dict(),"digest":digest,"args":vars(args),
                 "median":float(err.median()),"max":float(err.max())},root.with_suffix(".pt"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=2400)
    parser.add_argument("--groups",type=int,default=0)
    parser.add_argument("--name")
    parser.add_argument("--muzzle",action="store_true")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--batch",type=int,default=32)
    args=parser.parse_args()
    args.name=args.name or ("face" if args.muzzle else "eyes")
    assert not (args.muzzle and args.name=="eyes")
    train(args)
