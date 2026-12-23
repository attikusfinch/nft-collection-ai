"""Attribute fidelity and diversity under controlled prompt and seed changes.

The default score uses the training pairs only. --held evaluates the
separately reserved combinations after a model has been selected.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from vocabulary import combinations, holdout, CACHE
from data import dataset, extended_dataset, panel, label_view
from network import load_generator, shifted, noise_lut, NOISE_ZERO, NOISE_SCALE, conditioned, offsets, dimensions
from judge import load_judge, accuracy, recognize


def make_inputs(views, test, count, device, extra=False, subset=0):
    labels = combinations(test)
    assert len(labels) == (32 if test else 224)
    if views:
        labels = [(*p, v) for p in labels for v in range(5)]
    if extra:
        labels = [(*p,n,s) for p in labels for n in range(4) for s in range(3)]
    if subset:
        assert not test and 0 < subset <= len(labels)
        indices = np.random.default_rng(56741).permutation(len(labels))[:subset]
        labels = [labels[i] for i in indices]
    pairs = np.repeat(np.asarray(labels, dtype=np.int64), count, axis=0)
    # Separate streams across prompts. The first term depends only on split.
    counter = 427000000 + 1000000*int(test)
    seeds = np.arange(counter, counter+len(pairs), dtype=np.uint64)
    return torch.tensor(pairs, device=device), seeds


def expand(seeds, d, device):
    raw = b"".join(sha256(struct.pack(">Q", int(k))).digest() for k in seeds)
    a = np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, 32)[:, :d]
    return noise_lut()[a.astype(np.int64)].float().to(device)


class IntegerModel:
    """Read the packed release artifact, with no checkpoint dependency."""
    def __init__(self, filename, device):
        raw = zlib.decompress(filename.read_bytes())
        self.sha = sha256(raw).hexdigest()
        metadata = json.loads(filename.with_suffix(".json").read_text())
        assert self.sha == metadata["sha256"]
        self.extra = raw[:4] in (b"SCF3", b"SCF4", b"SCF5")
        self.view_codes = 4 if raw[:4] == b"SCF5" else 1
        self.views = self.extra or raw[:4] == b"SCF2"
        assert self.views or raw[:4] == b"SCF1"
        n = 8 + int.from_bytes(raw[4:8], "little")
        self.layers = json.loads(raw[8:n])
        self.dim = self.layers[0]["input"]
        self.spectrum = self.layers[-1].get("spectrum")
        self.size = self.layers[-1]["side"]*8 if self.spectrum else self.layers[-1]["side"] * self.layers[-1].get("growth", 2)
        if self.spectrum:
            from spectral_bytes import Jpeg
            self.jpeg=Jpeg(self.spectrum)
        assert bytes(noise_lut().tolist()) == raw[n:n+256]
        n += 256

        def take(dtype, shape):
            nonlocal n
            vec = np.frombuffer(raw, dtype=dtype, count=np.prod(shape), offset=n)
            n += vec.nbytes
            return torch.tensor(vec.reshape(shape), dtype=torch.float, device=device)

        self.offsets = offsets(self.views,self.extra,self.view_codes).to(device)
        count = sum(dimensions(self.views,self.extra,self.view_codes))
        for i, l in enumerate(self.layers):
            s, m, d = l["side"], l["rows"], l["input"]
            l["scale"] = torch.exp2(take("u1", (1, m, 1, 1)))
            if "route" in l:
                from network import WITH_EXTRA
                assert i>0 and self.extra and l["words"]
                l["w"] = take("i1", (WITH_EXTRA[l["route"]],m,d))
            else:
                l["w"] = take("i1", (m*s*s, d) if i==0 else (m, d, 1, 1))
            l["b"] = take("<u2", (count, m, s, s) if l["words"] else (1, m, 1, 1))
        assert n == len(raw)

    def raw(self,x,y):
        y=conditioned(y,x,self.view_codes,NOISE_ZERO)
        for j, l in enumerate(self.layers):
            if j == 0:
                x = F.linear(x, l["w"]).reshape(len(y), -1, l["side"], l["side"])
            else:
                if l["shift"]:
                    x = shifted(x, l["shift"])
                if "route" in l:
                    mat = l["w"].index_select(0, y[:,l["route"]])
                    x = torch.bmm(mat,x.flatten(2)).reshape(len(y), -1, l["side"], l["side"])
                else:
                    x = F.conv2d(x, l["w"])
            b = l["b"][y+self.offsets].sum(1) if l["words"] else l["b"]
            x = ((x+b-32768) / l["scale"]).floor().clamp(0, l["levels"])
            if l["shuffle"]:
                x = F.pixel_shuffle(x, l.get("growth", 2))
        return x.byte()

    def __call__(self,x,y):
        values=self.raw(x,y)
        return self.jpeg.rgb(values) if self.spectrum else values


class FloatModel:
    def __init__(self, filename, device):
        self.model, _ = load_generator(filename, device)
        self.sha = sha256(filename.read_bytes()).hexdigest()
        self.views = self.model.shape.views
        self.extra = self.model.shape.extra
        self.dim = self.model.shape.z
        self.size = self.model.shape.size
        self.spectrum = self.model.shape.spectrum

    def __call__(self, x, y):
        out = self.model((x-NOISE_ZERO)/NOISE_SCALE, y)
        return ((out + 1) * 127.5).round().clamp(0, 255).byte()


def model_of(filename, device):
    return (IntegerModel if filename.suffix == ".bin" else FloatModel)(filename, device)


def stats(v):
    x = v.detach().float().cpu().numpy()
    return {k: round(float(a), 4) for k, a in zip(["min","p05","median","mean","p95","max"],
            (x.min(), np.quantile(x, .05), np.median(x), x.mean(), np.quantile(x, .95), x.max()))}


def diversity(x, repeats):
    assert len(x) % repeats == 0 and repeats >= 2
    def delta(t):
        paired = t.reshape(-1, repeats, *t.shape[1:])
        return (paired - paired.roll(1, 1)).abs().flatten(2).mean(2)
    rgb, coarse = [], []
    for v in x.split(64*repeats):
        v=v.float()
        rgb.append(delta(v))
        coarse.append(delta(F.avg_pool2d(v, v.shape[-1]//16)))
    return dict(rgb=stats(torch.cat(rgb)), coarse=stats(torch.cat(coarse)))


def nearest(real, generated, device):
    from neighbors import nearest_rmse
    return stats(nearest_rmse(real, generated, device))


def tensor_digest(t):
    combined,unique=sha256(),set()
    for b in t.split(256):
        arr = b.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        combined.update(arr)
        unique.update(sha256(x).digest() for x in arr)
    return combined.hexdigest(),len(unique)


def validation_images(device, extra=False, size=64):
    if extra:
        real, y, views, sha = extended_dataset(device=device, validation=True, size=size,native=size==256)
    else:
        real, y, views, sha = dataset(4, start=36, device=device, size=size, native=size==256)
    val = torch.cat((y[:,:3], label_view(views, torch.zeros_like(views))[:, None], y[:,3:]), 1)
    return real, val, sha


def unseen_images(device, extra=False, size=64):
    assert size in (64,128,256) and (size!=256 or extra)
    root = CACHE/("test-native256" if size==256 else "test-extra" if extra else "test-256")
    with np.load(root/"heldout.npz") as d:
        if extra:
            expected = [(*x,v,n,s) for v,n,s,x in product(range(4), range(4), range(3), combinations(True))]
            first = 92800000
        else:
            expected = combinations(True)*12
            first = 91900000
        assert np.array_equal(d["seeds"], np.arange(len(expected))+first)
        x = torch.tensor(d["x"], device=device).permute(0, 3, 1, 2)
        y = torch.tensor(d["labels"], device=device, dtype=torch.long)
        np.testing.assert_array_equal(d["labels"], np.asarray(expected))
    assert x.shape==(len(expected),3,max(128,size),max(128,size)) and x.dtype==torch.uint8
    if size==64:
        x = F.interpolate(x.float(), size=64, mode="bicubic", antialias=True).round().clamp(0, 255).byte()
    v = y[:,3] if extra else torch.arange(len(x), device=device)//32 % 4
    def labels(flip):
        return torch.cat((y[:,:3], label_view(v, torch.full_like(v, flip))[:, None], y[:,4:]), 1)
    return torch.cat((x, x.flip(3))), torch.cat((labels(0), labels(1)))


def evaluate_model(net, judge, device, held, repeats, root, train=None, clip=None, subset=0):
    y, seeds = make_inputs(net.views, held, repeats, device, net.extra, subset)
    z = expand(seeds, net.dim, device)
    # A full 256px census exceeds 10 GB. Keep the native bytes on the
    # host and stream only mini-batches through the recognizers.
    resident = device if net.size<256 else "cpu"
    images = torch.empty((len(y),3,net.size,net.size),dtype=torch.uint8,device=resident)
    raw_hash=sha256()
    for a,b,out in zip(z.split(64),y.split(64),images.split(64)):
        if isinstance(net,IntegerModel):
            raw = net.raw(a,b)
            raw_hash.update(raw.permute(0,2,3,1).contiguous().cpu().numpy())
            out.copy_(net.jpeg.rgb(raw) if net.spectrum else raw)
        else:
            out.copy_(net(a,b))
    digest, unique = tensor_digest(images)
    assert unique == len(images)
    metrics = accuracy(recognize(judge, images), y)
    result = dict(combinations=len(y)//repeats, samples=len(y), uniqueRGB=unique, digest=digest,
                  judge=metrics, variation=diversity(images, repeats))
    if isinstance(net,IntegerModel):
        result["rawDigest"]=raw_hash.hexdigest()
    if train is not None:
        result["nearestTrainRMSE"] = nearest(train, images, device)
        result["nearestSide"] = int(train.shape[-1])
    if clip is not None:
        result["clip"] = clip.measure(images, y)
    name = "held" if held else "seen"
    if held:
        rows = 60 if net.extra else 5 if net.views else 1
        take = images[::repeats].reshape(32, rows, 3, net.size, net.size)
        # Make a survey contact sheet; the examples in held.png below
        # retain all native pixels. Never score the thumbnail copy.
        survey = take.flatten(0,1)
        if net.size>128:
            survey = torch.cat([F.interpolate(x.float(),size=128,mode="bicubic",antialias=True)
                                 .round().clamp(0,255).byte() for x in survey.split(32)])
        panel(survey.float()/127.5-1, 30 if net.extra else rows*2, root/(name+"-all.png"), scale=1 if net.extra else 2)
        ix = torch.arange(32, device=resident)
        panel(take[ix, (ix*17) % rows].float()/127.5-1, 8, root/(name+".png"), scale=1 if net.size==256 else 2)
    else:
        indices = np.random.default_rng(630).permutation(len(images)//repeats)[:32]*repeats
        picked = np.stack((indices, indices+1), 1).reshape(-1)
        panel(images[picked].float()/127.5-1, 8, root/(name+".png"), scale=1 if net.size==256 else 2)
    print(name, "n", len(images), "ok", metrics["correct"], "triple", metrics["triple"],
          "joint", metrics["joint"], "variation", result["variation"]["coarse"]["mean"], flush=True)
    if clip is not None:
        print("open_clip", result["clip"]["correct"], "triple", result["clip"]["triple"], flush=True)
    return result


@torch.inference_mode()
def main(args):
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pilot = model_of(args.source[0], "cpu")
    extra,side=pilot.extra,pilot.size
    if args.held:
        assert not args.subset
    judge, data_hash = load_judge(args.device, CACHE / ("judge-extra.pt" if extra else "judge.pt"))
    clip = None
    if args.clip:
        from independent import Clip
        clip = Clip(args.device)
    training = None
    digest = None
    if args.nearest:
        training, _, _, digest = (extended_dataset(device="cpu",size=side,native=side==256)
                                  if extra else dataset(36, device="cpu",size=side))
        if side!=256:
            assert digest == data_hash
    validation_side = side if args.native else min(side,128)
    validation, labels, val_hash = validation_images(args.device, extra, validation_side)
    base = dict(trainingDigest=data_hash, validationDigest=val_hash,validationSide=validation_side,
                validation=accuracy(recognize(judge, validation), labels))
    if digest and side==256:
        base["nativeDigest"] = digest
    if clip:
        base["validationClip"] = clip.measure(validation, labels)
    if args.held:
        x, labels = unseen_images(args.device, extra, validation_side)
        base["unseenTeacher"] = accuracy(recognize(judge, x), labels)
        if clip:
            base["unseenTeacherClip"] = clip.measure(x, labels)
    for filename in args.source:
        net = model_of(filename, args.device)
        assert net.extra == extra and net.size==side
        if digest and side==256:
            if isinstance(net,IntegerModel):
                assert json.loads(filename.with_suffix(".json").read_text())["nativeDigest"]==digest
            else:
                assert torch.load(filename,map_location="cpu",weights_only=True)["nativeDigest"]==digest
        root = CACHE / "eval" / (filename.parent.name + "-" + filename.stem)
        if args.subset:
            root = root/("subset-"+str(args.subset))
        root.mkdir(parents=True, exist_ok=True)
        result = {**base, "model": net.sha, "repeats": args.repeats, "side":side, "extra":extra}
        print(filename, flush=True)
        for split in range(1+int(args.held)):
            result["held" if split else "seen"] = evaluate_model(
                net, judge, args.device, bool(split), args.repeats, root, training, clip, args.subset)
        (root / "score.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="+", type=Path)
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--nearest", action="store_true")
    parser.add_argument("--native",action="store_true",help="Evaluate the teacher at native 256px")
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    main(parser.parse_args())
