"""Held-out fidelity and paired diversity of the on-chain integer approximation."""
import argparse
import hashlib
from tempfile import TemporaryDirectory
import json
from pathlib import Path

from PIL import Image
import torch as t
import numpy as np
from samples import inputs, data, TRAIN, TEST, CACHE, ROOT
from train import D, noise, groups
from transform import spatial


def average(x):
    return t.nn.functional.avg_pool2d(x, 8, stride=4)


def compare(x, y):
    # Both are uint8 luminance values, cast to floating point before subtraction.
    err = x-y
    a,b = x.flatten(0,1)[:,None], y.flatten(0,1)[:,None]
    u,v = average(a), average(b)
    c1,c2 = (0.01*255)**2, (0.03*255)**2
    structure = (2*(average(a*b)-u*v) + c2)/(average(a*a)+average(b*b)-u*u-v*v+c2)
    ssim = (2*u*v+c1)/(u*u+v*v+c1)*structure
    # Adjacent independent seeds with the same pose have a paired L1 distance.
    change = lambda z: t.diff(z,dim=1).abs().mean((2,3)).mean(1)
    return dict(mae=err.abs().mean((2,3)), mse=err.square().mean((2,3)),
                ssim=ssim.flatten(1).mean(1), edges=t.diff(err).abs().mean((2,3)),
                baselineVariation=change(x), studentVariation=change(y))


def summarize(parts):
    metrics = {}
    for key in parts[0]:
        values = t.cat([p[key].flatten() for p in parts])
        metrics[key] = float(values.mean())
        if key=="ssim":
            metrics["ssimMin"] = float(values.min())
            metrics["ssimP05"] = float(values.quantile(.05))
        if key=="mae":
            metrics["maeMax"] = float(values.max())
            metrics["maeP95"] = float(values.quantile(.95))
            metrics["count"] = values.numel()
    metrics["psnr"] = float(10*np.log10(255**2/metrics["mse"]))
    return {k:round(v,6) for k,v in metrics.items()}


def pair_image(ids, x, y, dest):
    palettes = json.loads((ROOT/"prism"/"palettes.json").read_text())
    images = []
    for (theme,seed),a,b in zip(ids,x,y):
        light = (seed^(seed>>7)^(seed>>14))&3
        lut = np.asarray(palettes[theme], "u1").reshape(4,256,3)[light]
        images.append(np.concatenate((lut[a],lut[b]),1))
    tile = np.stack(images).reshape(-1,4,128,256,3).transpose(0,2,1,3,4).reshape(-1,1024,3)
    Image.fromarray(tile).save(dest)


def run(artifact, name):
    t.backends.cuda.matmul.fp32_precision = "ieee"
    plan = inputs()
    np.testing.assert_array_equal(np.load(CACHE / "inputs.npy"), plan)
    ids = plan[:,TRAIN:]
    a = np.load(artifact)
    codes = t.tensor(a["codes"], device=D).float()
    weights = t.tensor(a["weights"],device=D).float()
    v = noise(ids)
    batch = data()
    report = [[],[]]
    rows = []
    for start in range(0,960,30):
        ix = slice(start,start+30)
        x = t.tensor(batch[ix,TRAIN:].copy(),device=D).float()
        y = spatial(codes[ix], weights[groups()[ix]], v[ix])
        rows.append(y.byte().cpu().numpy())
        report[0].append(compare(x[:,:TEST],y[:,:TEST]))
        report[1].append(compare(x[:,TEST:],y[:,TEST:]))
    # Link the result to the exact bytes used by the TVM compiler.
    from export import encode
    with TemporaryDirectory() as work:
        binary = Path(work)/"measured.bin"
        encode(binary, artifact)
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    metrics = dict(model=digest, test=summarize(report[0]), edition=summarize(report[1]))
    print(json.dumps(metrics,indent=2))
    (CACHE/(name+".json")).write_text(json.dumps(metrics,indent=2)+"\n")
    y = np.concatenate(rows)
    y[:,-4:].tofile(CACHE/(name+".bin"))
    ii = np.arange(20)*48 + np.arange(20)*19%48
    pair_image(ids[ii,-1], batch[ii,-1], y[ii,-1], CACHE/(name+".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit",type=Path,default=CACHE / "refined.npz")
    p.add_argument("--name",default="evaluation")
    args = p.parse_args()
    run(args.fit,args.name)
