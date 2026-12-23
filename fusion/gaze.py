"""Eye detail and paired appearance at the same scale as the teacher.

This is a training diagnostic. The locator guides crops in some training
runs. Its confidence is NOT a human rating or a measure of eye quality.
For each description retain the predicted geometry and compare the contrast
of both pupils, including the weaker of the two. Include weak localizations
in the statistics and show them separately for visual inspection.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from data import panel
from eye_loss import windows
from exposure import measurements, subsets
from evaluate import expand, model_of, stats, validation_images, unseen_images
from landmarks import load_locator
from vocabulary import CACHE


def metrics(locator, x):
    if x.size(-1) != 128:
        x = F.interpolate(x.float(),size=128,mode="bicubic",antialias=True).clamp(0,255)
    img = x.float()/127.5-1
    loc,conf = locator.locate(img)
    # Horizontal reflection is a second reading of the same picture.
    mirror,_ = locator.locate(img.flip(3))
    mirror = mirror.flip(1)
    mirror[:,:,0] = 127-mirror[:,:,0]
    drift = (loc-mirror).norm(dim=2).amax(1)
    # A 16px region covers iris, pupil, highlights and eyelid. Use an
    # integer crop, without any interpolation on a 128px generator.
    patch = windows(x.float(), loc.round().long(),16).reshape(-1,2,3,16,16)
    y = patch[:,:,0]*0.299+patch[:,:,1]*0.587+patch[:,:,2]*0.114
    grad = (y.diff(dim=2).abs().mean((2,3))+y.diff(dim=3).abs().mean((2,3)))*0.5
    weak = grad.amin(1)
    spans = y.flatten(2).amax(2)-y.flatten(2).amin(2)
    ratio = weak / grad.amax(1).clamp_min(1e-5)
    pupil = F.avg_pool2d(y,3,1)
    pupil = F.normalize((pupil-pupil.mean((2,3),keepdim=True)).flatten(2),dim=2)
    similarity = (pupil[:,0]*pupil[:,1]).sum(1)
    dx,dy = (loc[:,1]-loc[:,0]).unbind(1)
    return dict(confidence=conf.amin(1),separation=dx,verticalOffset=dy.abs(),
                reflectionError=drift, weakerEyeGradient=weak,contrastRatio=ratio,
                weakerEyeRange=spans.amin(1), mirroredCorrelation=similarity,**measurements(x.float(),loc))


def measure(locator,x,labels=None):
    chunks = [metrics(locator,b) for b in x.split(48)]
    data = {k:torch.cat([row[k] for row in chunks]) for k in chunks[0]}
    out = {name:stats(v) for name,v in data.items()}
    suspect = ((data["separation"]<14)|(data["separation"]>49)|
               (data["reflectionError"]>5)|(data["confidence"]<0.55))
    out["unstableLocalization"] = int(suspect.sum())
    out["count"] = len(x)
    if labels is not None:
        out["cohorts"] = subsets(data,labels,stats)
    # Include the 16 least stable detections as a stress gallery,
    # intentionally not representative of the full sample.
    ix = (data["reflectionError"] + 5*(1-data["confidence"])).topk(16).indices
    return out, ix


def log(name,row):
    print(name,"unstable",row["unstableLocalization"],"/",row["count"],
          "eye gradient",row["weakerEyeGradient"]["mean"],
          "ratio",row["contrastRatio"]["mean"],
          "correlation",row["mirroredCorrelation"]["mean"],
          "flip",row["reflectionError"]["median"],
          "white",row["cohorts"]["white"]["highlightFraction"]["mean"],
          "dark",row["cohorts"]["black"]["shadowFraction"]["mean"],
          "rim",row["cohorts"]["glasses"]["rimContrast"]["mean"],flush=True)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device = args.device
    locator = load_locator(device,CACHE/(args.locator+".pt"))
    extra = model_of(args.source[0],"cpu").extra
    for split in range(1+int(args.held)):
        if split:
            images,y = unseen_images(device,extra,128)
            images,y = images[:len(images)//2], y[:len(y)//2]
        else:
            images,y,_ = validation_images(device,extra,128)
        name = "held" if split else "seen"
        ref,_ = measure(locator,images,y)
        log("teacher",ref)
        for file in args.source:
            net = model_of(file,device)
            assert net.extra==extra and net.views
            seeds = np.arange(len(y),dtype=np.uint64)+833000000+100000*split
            z = expand(seeds,net.dim,device)
            x = torch.cat([net(a,b) for a,b in zip(z.split(64),y.split(64))])
            record,ix = measure(locator,x,labels=y)
            root = CACHE/"eval"/(file.parent.name+"-"+file.stem)
            root.mkdir(exist_ok=True,parents=True)
            panel(x[ix].float()/127.5-1,4,root/("gaze-"+name+"-stress.png"),scale=2)
            result = dict(model=net.sha,locatorDataset=locator.digest,side=net.size,teacher=ref,
                          network=record,stressIndices=ix.cpu().tolist(),firstSeed=int(seeds[0]))
            (root/("gaze-"+name+".json")).write_text(json.dumps(result,indent=2)+"\n")
            log(root.name,record)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("source",nargs="+",type=Path)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    ap.add_argument("--locator",default="eyes")
    ap.add_argument("--held",action="store_true")
    main(ap.parse_args())
