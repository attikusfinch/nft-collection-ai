"""Held-out comparison of exported models with the local teacher.

Requests come from the first 768 reserved drawings. Every model receives the
same labels and two seeds each, rendered through the released integer decoder.
"""
import json
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from breeds import CACHE, HERE, VALIDATION, Vision

VIEW = {0: 0, 1: 1, 2: 3, 3: 4}  # Teacher poses use the four recorded view names.


def features(vision, x):
    out = []
    for i in range(0, len(x), 64):
        t = torch.as_tensor(x[i:i+64].copy()).cuda().permute(0, 3, 1, 2).float()/255
        t = F.interpolate(t, size=126, mode="bilinear", antialias=True)
        with torch.no_grad():
            out.append(vision.net((t - vision.mu)/vision.sigma).float())
    return torch.cat(out).double()


def frechet(a, b):
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    ev = torch.linalg.eigvals(ca @ cb).real.clamp(min=0).sqrt().sum()
    return float((a.mean(0) - b.mean(0)).square().sum() + ca.trace() + cb.trace() - 2*ev)


def lattice(x):
    x = x.astype("f4").mean(-1)
    g = (np.abs(np.diff(x, axis=2)).mean((0, 1)) + np.abs(np.diff(x, axis=1)).mean((0, 2)))/2
    e = np.arange(1, 128) % 4 == 0
    return float(g[e].mean()/g[~e].mean())


def main():
    d = np.load(CACHE / "breeds/part-00000.npz")
    x, y = d["x"][:VALIDATION], d["y"][:VALIDATION]
    vision = Vision().cuda()
    real = features(vision, x)
    # Two halves of the teacher set the scale of an unavoidable gap.
    report = {"teacher": {"grid": round(lattice(x), 3)}}
    jobs = [[[int(a) for a in (r[0], r[1], r[2], VIEW[int(r[3])], r[4], r[5])], 9000000 + 1000*k + i]
            for k in range(2) for i, r in enumerate(y)]
    work = CACHE / "compare"
    work.mkdir(exist_ok=True)
    (work / "jobs.json").write_text(json.dumps(jobs))
    sheet = [np.concatenate(list(x[:12]), 1)]
    for name in sys.argv[1:]:
        subprocess.run(["node", str(HERE / "compare-breeds.cjs"), name, str(work / "jobs.json"), str(work / "out.rgb")], check=True)
        g = np.fromfile(work / "out.rgb", "u1").reshape(-1, 128, 128, 3)
        f = features(vision, g)
        a, b = f.chunk(2)
        p, q = np.split(g.astype("f4"), 2)
        report[name] = dict(
            frechet=round((frechet(real, a) + frechet(real, b))/2, 1),
            similarity=round(float(F.cosine_similarity(real, a).mean()), 4),
            seedRMSE=round(float(np.median(np.sqrt(((p - q)**2).mean((1, 2, 3))))), 1),
            seedDINO=round(float((1 - F.cosine_similarity(a, b)).median()), 4), grid=round(lattice(g), 3))
        sheet += [np.concatenate(list(part[:12]), 1) for part in np.split(g, 2)]
    print(json.dumps(report, indent=1))
    Image.fromarray(np.concatenate(sheet)).save(work / "sheet.png")


if __name__ == "__main__":
    main()
