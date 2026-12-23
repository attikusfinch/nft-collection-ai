"""Measure the exported output and replay signed images from the TVM getter.

This is a development diagnostic, not a face-quality classifier. The
detector also guides training. Keep a separate stress set for inspection.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from data import panel
from evaluate import expand, model_of, stats, validation_images, unseen_images
from face import geometry, normalized_faces, stable_positions, symmetry, binocular_stats
from landmarks import load_locator
from vocabulary import CACHE


def canvas(x):
    t = x.float()
    if t.size(-1) != 128:
        t = F.interpolate(t, size=128, mode="bicubic", antialias=True)
    return t.clamp(0, 255) / 127.5 - 1


def read_face(locator, images):
    x = canvas(images)
    p, confidence, drift = stable_positions(locator, x)
    faces = normalized_faces(x, p)
    balance, corr = binocular_stats(faces)
    eye, muzzle = symmetry(faces).unbind(1)
    offset, length, mouth, lower = geometry(p).unbind(1)
    return dict(eyeAsymmetry=eye, muzzleAsymmetry=muzzle, contrastBalance=balance,
                eyeCorrelation=corr, noseOffset=offset.abs(), noseHeight=length,
                mouthOffset=mouth.abs(), mouthHeight=lower,
                lowConfidence=1-confidence.amin(1), drift=drift.amax(1)), p


def measure(locator, images, labels):
    grouped = [read_face(locator, v) for v in images.split(48)]
    all_pts = torch.cat([p for _, p in grouped])
    d = {k:torch.cat([row[k] for row, _ in grouped]) for k in grouped[0][0]}
    front = labels[:, 3] == 0
    profile = (labels[:, 3] == 1) | (labels[:, 3] == 2)
    def summarize(use):
        return dict(count=int(use.sum()), **{k:stats(v[use]) for k,v in d.items()})
    summary = dict(all=summarize(torch.ones_like(front)), front=summarize(front),
                   profile=summarize(profile), tilted=summarize(labels[:, 3] == 3),
                   up=summarize(labels[:, 3] == 4))
    # Rank only for the error gallery. Never discard an example or use
    # rankings to select which result to give a buyer.
    error = (d["drift"].clamp_max(7) * .14 + d["lowConfidence"] +
             (1-d["contrastBalance"]) + .5*(1-d["eyeCorrelation"]) +
             d["mouthOffset"].clamp_max(.2) * 3 +
             (.35 + .65 * front.float()) * (d["eyeAsymmetry"] + d["muzzleAsymmetry"]))
    order = torch.argsort(error, descending=True)[:16]
    return summary, order, all_pts


def log(name, stats):
    print(name, "front", stats["front"]["count"],
          *(k+"="+str(stats["front"][k]["mean"]) for k in
            ("eyeAsymmetry", "muzzleAsymmetry", "contrastBalance", "eyeCorrelation",
             "noseOffset", "mouthOffset")), "profile nose", stats["profile"]["noseOffset"]["mean"], flush=True)


def delta(original, compressed, a, b):
    diff = (canvas(original) - canvas(compressed)).abs() * 127.5
    shifts = (a-b).norm(dim=-1)
    return dict(rgb=stats(diff.mean((1, 2, 3))),
                face=stats(normalized_faces(diff, a).mean((1, 2, 3))),
                maxLandmark=stats(shifts.amax(1)),
                landmarks=[stats(v) for v in shifts.unbind(1)])


def replay(locator, net, reference, device):
    directory = CACHE / "parity" / net.sha
    orders = json.loads((directory / "orders.json").read_text(encoding="utf8"))
    assert orders["model"] == net.sha and orders["source"] == reference.sha
    rows = orders["rows"]
    y = torch.tensor([v["labels"] for v in rows], device=device)
    seeds = np.asarray([int(v["seed"]) for v in rows], dtype=np.uint64)
    z = expand(seeds, net.dim, device)
    a, b = reference(z, y), net(z, y)
    files = []
    for row in rows:
        src = directory / row["file"]
        assert sha256(src.read_bytes()).hexdigest() == row["expected"] == row["actual"]
        with Image.open(src) as im:
            files.append(np.array(im.convert("RGB")))
    tvm = torch.tensor(np.stack(files), device=device).permute(0, 3, 1, 2)
    assert torch.equal(tvm, b), "Integer renderer and decoded on-chain image differ"
    faces = [read_face(locator, t)[1] for t in (a, b)]
    values = delta(a, b, *faces)
    values.update(count=len(rows), differentPixels=int((tvm != b).any(1).sum()))
    for i in range(0, len(rows), 4):
        group = torch.stack([canvas(t[i:i+4]) for t in (a, b, tvm)], dim=0)
        panel(group.flatten(0, 1), 4, directory / f"stages-{i}.png", scale=2)
    print("Signed NFT parity", len(rows), "pixel mismatches", values["differentPixels"], flush=True)
    return values


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    locator = load_locator(args.device, CACHE / "face.pt")
    if args.held:
        images, labels = unseen_images(args.device, True, 128)
        # Only one copy of each pair, no reflection augmentation.
        images, labels = images.chunk(2)[0], labels.chunk(2)[0]
    else:
        images, labels, _ = validation_images(args.device, True, 128)
    block = "held" if args.held else "seen"
    truth, _, _ = measure(locator, images, labels)
    log("teacher",truth)
    start = 833000000 + 100000 * int(args.held)
    seeds = np.arange(len(images), dtype=np.uint64) + start
    for path in args.models:
        net = model_of(path, args.device)
        assert net.extra
        root = CACHE / "eval" / (path.parent.name + "-" + path.stem)
        root.mkdir(exist_ok=True, parents=True)
        z = expand(seeds, net.dim, args.device)

        def frames(m):
            return torch.cat([m(a, b) for a, b in zip(z.split(48), labels.split(48))])

        x = frames(net)
        report, ix, points = measure(locator, x, labels)
        panel(canvas(x[ix]), 4, root / f"face-{block}-stress.png", scale=2)
        rng = np.random.default_rng(12261)
        sample = rng.permutation(len(x))[:48].copy()
        panel(canvas(x[sample]), 8, root / f"face-{block}.png")
        report = dict(network=report, teacher=truth, firstSeed=start,
                      stressIndices=ix.tolist(), model=net.sha, detectorData=locator.digest)
        log(root.name,report["network"])
        if args.float_model:
            assert len(args.models) == 1
            reference = model_of(args.float_model, args.device)
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            assert reference.sha == meta["sourceSHA256"]
            report["floatSHA256"] = reference.sha
            before = frames(reference)
            stats_before, _, p = measure(locator, before, labels)
            report["original"] = stats_before
            log("float",stats_before)
            diff = delta(before, x, p, points)
            high = (p - points).norm(dim=-1).amax(1)
            flagged = high.topk(12).indices
            diff["largestIndices"] = flagged.tolist()
            diff["over2px"] = int((high > 2).sum())
            gallery = torch.stack((canvas(before[flagged]), canvas(x[flagged])), 1)
            panel(gallery.flatten(0, 1), 6, root / f"shift-{block}.png", scale=2)
            report["quantization"] = diff
            print("quantization MAE",diff["rgb"]["mean"], "face",diff["face"]["mean"],
                  "maximum landmark motion",diff["maxLandmark"], flush=True)
            if args.parity:
                report["signed"] = replay(locator, net, reference, args.device)
        (root / f"face-{block}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--float-model", type=Path)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    assert not args.parity or args.float_model
    evaluate(args)
