"""Validation images paired by description and a fixed sequence of seeds.

The blur score can reward noise. Report substantial edge energy and the
dependence of edge strength on the 4- and 8-pixel grid as well. Measure
the actual decoded output at a common display size. A 64px model is
upsampled for this diagnostic only. No filter is applied to the NFT.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import panel
from evaluate import expand, model_of, stats, validation_images, unseen_images
from judge import accuracy
from sharpness import detail, edge_width
from vocabulary import CACHE


def blur_and_edges(images, side=128):
    assert side in (128,256)
    scale = side//128
    levels, phases, details, widths = [], [], [], []
    for x in images.split(64):
        x = x.float()
        if x.shape[-1] != side:
            x = F.interpolate(x, size=side, mode="bicubic", antialias=True).clamp(0, 255)
        l = x[:,0]*0.299 + x[:,1]*0.587 + x[:,2]*0.114
        details.append(detail(l))
        widths.append(edge_width(l))
        # Use a 9-pixel box blur, ignoring the padding margin.
        def axis(y):
            avg = F.avg_pool2d(y.unsqueeze(1), (1,9), stride=1)[:,0]
            native = y[:,:,4:-4]
            d = native.diff(dim=2).abs()
            diff = avg.diff(dim=2).abs()
            loss = F.relu(d-diff).sum((1,2))
            blur = 1-loss/d.sum((1,2)).clamp_min(1e-6)
            grid = y.diff(dim=2).abs()[:,:,7:-8].reshape(len(y),side,-1,8).mean((1,2))
            center = d[:,36*scale:92*scale,24*scale:96*scale]
            return torch.stack((blur, center.mean((1,2)),
                                center.square().mean((1,2)).sqrt()),1), grid
        a, u = axis(l)
        b, v = axis(l.transpose(1,2))
        levels.append(torch.stack((torch.maximum(a[:,0],b[:,0]),
                                   (a[:,1]+b[:,1])/2, (a[:,2]+b[:,2])/2), 1))
        phases.append(torch.stack((u, v), 1))
    values = torch.cat(levels)
    contrast,coherence,noise = torch.cat(details).unbind(1)
    sums, counts = (torch.cat(items) for items in zip(*widths))
    good = counts>0
    width = stats(sums[good]/counts[good]) if good.any() else None
    profile = torch.cat(phases).mean(0)
    rel = profile/profile.mean(1, keepdim=True).clamp_min(1e-6)
    return dict(blur=stats(values[:,0]), faceGradient=stats(values[:,1]),
                faceRmsGradient=stats(values[:,2]),
                edgeWidth=width, edgeImages=int(good.sum()), edgeCount=int(counts.sum()),
                strongEdge=stats(contrast),edgeCoherence=stats(coherence),flatResidual=stats(noise),
                gridModulation=round(float((rel-1).square().mean().sqrt()), 6),
                seam8=[round(float(x), 5) for x in rel[:,0]],
                seam4=[round(float(x), 5) for x in rel[:,[0,4]].mean(1)])


def mmd(x, y):
    # Unbiased polynomial MMD in external CLIP feature space. This is not
    # an Inception score. Exclude the paired observations on each diagonal.
    x, y = F.normalize(x.double(), dim=1), F.normalize(y.double(), dim=1)
    assert x.shape == y.shape
    def offdiag(a, b):
        total = a.new_zeros(())
        for start in range(0, len(a), 256):
            t = (a[start:start+256] @ b.T).add_(1).pow_(3)
            total += t.sum() - t[:, start:start+len(t)].trace()
        return total
    n = len(x)
    return float((offdiag(x,x)+offdiag(y,y)-2*offdiag(x,y))/(n*(n-1)))


def judge_clip(clip, x, labels, reference=None):
    f = clip.features(x)
    ans = dict(recognition=accuracy(f@clip.text.T,labels))
    if reference is not None:
        ans["matchedCosine"] = stats(F.cosine_similarity(f, reference))
        ans["distributionMMD2"] = round(mmd(f, reference), 8)
    return ans, f


def sheet(x, path):
    indices = np.random.default_rng(12261).permutation(len(x))[:48].copy()
    take = x[indices].float()
    if take.size(-1)==256:
        panel(take[:16]/127.5-1, 4, path.with_name(path.stem+"-native.png"))
        panel(take[:16,:,64:192,64:192]/127.5-1, 4, path.with_name(path.stem+"-native-center.png"),scale=2)
    if take.size(-1)!=128:
        take = F.interpolate(take, size=128, mode="bicubic", antialias=True)
    panel(take/127.5-1, 8, path)
    eyes = take[:16,:,32:96,32:96]
    panel(eyes/127.5-1, 4, path.with_name(path.stem+"-center.png"), scale=3)


def log(name, obj):
    print(name, "blur", obj["blur"]["mean"], "center", obj["faceGradient"]["mean"],
          "grid", obj["gridModulation"], "seams", obj["seam8"],
          "contrast",obj["strongEdge"]["mean"],"coherence",obj["edgeCoherence"]["mean"],
          "residual",obj["flatResidual"]["mean"], "width",(obj["edgeWidth"] or {}).get("mean"),flush=True)
    if "clip" in obj:
        stats = obj["clip"]
        a = stats["recognition"]
        print("CLIP", a["correct"], "triple", a["triple"], "appearance", a["appearance"],
              "of", a["n"], "cosine", stats.get("matchedCosine",{}).get("mean"),
              "MMD2", stats.get("distributionMMD2"), flush=True)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    extra = not args.shared and model_of(args.source[0], "cpu").extra
    clip = None
    if args.clip:
        from independent import Clip
        clip = Clip(device)
    ref_size=256 if args.native else 128
    assert not args.native or extra or (args.shared and not args.held)
    labels_and_images = validation_images(device, extra, ref_size)
    for split in range(1 + int(args.held)):
        name = ("common-" if args.shared else "")+("native-" if args.native else "")+("held" if split else "seen")
        if split:
            images, y = unseen_images(device, extra, ref_size)
            # Do not double the count by including reflected examples.
            images, y = images[:len(images)//2], y[:len(y)//2]
        else:
            images,y,_ = labels_and_images
        digest = sha256(y.cpu().numpy().tobytes()).hexdigest()
        ref = blur_and_edges(images,ref_size)
        features = None
        if clip:
            ref["clip"],features = judge_clip(clip, images, y)
        log("teacher",ref)
        reference = CACHE / "eval" / ("teacher-extra" if extra else "teacher")
        reference.mkdir(exist_ok=True, parents=True)
        sheet(images, reference/("fidelity-"+name+".png"))
        for file in args.source:
            net = model_of(file, device)
            assert (net.extra==extra or args.shared) and net.views
            labels = F.pad(y,(0,2)) if net.extra and args.shared else y
            seeds=np.arange(len(y),dtype=np.uint64) + 833000000 + 100000*split
            z = expand(seeds, net.dim, device)
            x = torch.cat([net(a,b) for a,b in zip(z.split(64), labels.split(64))])
            record=blur_and_edges(x,ref_size)
            if clip:
                record["clip"],_=judge_clip(clip,x,y,features)
            root=CACHE/"eval"/(file.parent.name+"-"+file.stem)
            root.mkdir(exist_ok=True,parents=True)
            sheet(x,root/("fidelity-"+name+".png"))
            result=dict(model=net.sha, side=net.size, evaluationSide=ref_size, examples=len(y), firstSeed=int(seeds[0]),
                        labels=digest, network=record, teacher=ref)
            (root/("fidelity-"+name+".json")).write_text(json.dumps(result,indent=2)+"\n")
            log(root.name,record)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",nargs="+",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--clip",action="store_true")
    parser.add_argument("--held",action="store_true")
    parser.add_argument("--native",action="store_true",help="Evaluate at 256px with native teacher frames")
    parser.add_argument("--shared",action="store_true",help="Common painting/no neckwear prompts across SCF2 and SCF3")
    main(parser.parse_args())
