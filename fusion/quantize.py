"""Fold BN and certify packed arithmetic on the entire input cube.

Layer representation:
    a[p] = clamp( (sum_i W[p or 0,i] * x[p,i] + B[p] - 32768) >> k )
B is either constant per row or the sum of independent unsigned word embeddings.
No range bound in this module relies on a dataset or on sampled activations.
"""
import argparse
import json
import hashlib
import zlib
import struct
from pathlib import Path
from copy import deepcopy
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from network import (
    FACTORS, CLIP, LEVELS, NOISE_SCALE, NOISE_ZERO, noise_lut,
    load_generator, shifted, dimensions, offsets, conditioned,
)
from data import panel, samples, training_labels
from vocabulary import CACHE, HERE, combinations


def noise(n, d, device, lut):
    return lut[torch.randint(256, (n, d), device=device)]


def fold(bn, repeat=1):
    gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    bias = bn.bias - gain*bn.running_mean
    return gain.repeat_interleave(repeat), bias.repeat_interleave(repeat)


@torch.no_grad()
def calibrate(g, device, batches=48, n=128, keep_bn=False):
    # Recompute the moving statistics for the EMA weights and the discrete
    # deployment noise. Use training combinations only.
    labels = training_labels(g.shape.views, device, g.shape.extra)
    lut = (noise_lut().float().to(device)-NOISE_ZERO) / NOISE_SCALE
    stats = []
    if not keep_bn:
        for layer in g.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
    g.train(not keep_bn)
    for _ in range(batches):
        z = noise(n, g.shape.z, device, lut)
        y = labels[torch.randint(len(labels), (n,), device=device)]
        y = conditioned(y, z, g.shape.view_codes)
        if keep_bn:
            # Consume the very same random inputs as the baseline. These
            # passes cannot change a frozen checkpoint's running moments.
            continue
        x = g.stem(z, y)
        # The last projection does not feed another BatchNorm layer.
        # Avoid decoding thousands of 256px frames during calibration.
        for layer in g.layers[:-1]:
            x = layer(x,y)
    g.eval()
    for _ in range(8):
        z = noise(n, g.shape.z, device, lut)
        y = labels[torch.randint(len(labels), (n,), device=device)]
        y = conditioned(y, z, g.shape.view_codes)
        x = g.stem(z, y)
        now = [z.new_full((g.shape.z,), float(NOISE_ZERO))]
        for layer in g.layers:
            v = shifted(x, layer.shift) if layer.shift else x
            now.append(v.mean((0, 2, 3)) * (LEVELS / CLIP))
            if layer is not g.layers[-1]:
                x = layer(x, y)
        if not stats:
            stats = now
        else:
            stats = [a + b for a, b in zip(stats, now)]
    return [v/8 for v in stats]


def word_sizes(count):
    sizes = dimensions(count >= 25, count >= 32, 4 if count == 47 else 1)
    assert sum(sizes) == count
    return sizes


def bounds(w, b, route=-1):
    # W: [rows, sites or 1, inputs]; B: [1 or 20, rows, sites or 1].
    # The three factor ranges may be summed independently, including every
    # combination withheld from training.
    groups = b.split(word_sizes(len(b)), dim=0) if len(b)>1 else [b]
    least = sum(t.amin(0) for t in groups)
    most = sum(t.amax(0) for t in groups)
    neg = w.clamp_max(0).sum(2) * LEVELS
    pos = w.clamp_min(0).sum(2) * LEVELS
    # For a bank of matrices certify even the conservative case in
    # which the matrix and the attribute's grid are chosen independently.
    if route >= 0:
        neg = neg.amin(1, keepdim=True)
        pos = pos.amax(1, keepdim=True)
    return (neg + least).amin(1), (pos + most).amax(1), neg.amin(1), pos.amax(1)


def rounded(v):
    return v + (v.round()-v).detach()


class PackedLayer(nn.Module):
    def __init__(self, name, w, b, mean, side, step=0, up=False, last=False, margin=0.04, spectrum=(), growth=2, route=-1):
        super().__init__()
        self.name = name
        self.stem = name == "stem"
        self.side, self.step, self.up = side, step, up
        self.spectrum = spectrum
        self.growth = growth
        self.levels = 127 if spectrum else 255 if last else LEVELS
        self.has_words = len(b) > 1
        n, p, d = w.shape
        self.route = route
        self.branches = dimensions(True,True)[route] if route >= 0 else 1
        assert p == (side**2 if self.stem else self.branches)
        if route >= 0:
            assert not self.stem and not last and len(b)==32 and 0<=route<6
            self.first = sum(dimensions(True,True)[:route])
        self.views = len(b) >= 25
        self.extra = len(b) >= 32
        self.view_codes = 4 if len(b) == 47 else 1
        self.sizes = word_sizes(len(b)) if self.has_words else (1,)
        self.terms = len(self.sizes)
        assert b.shape == (sum(self.sizes), n,
                           side**2 if self.has_words else 1)
        self.w = nn.Parameter(w.contiguous())
        self.b = nn.Parameter(b.contiguous())
        self.register_buffer("center", mean)
        self.register_buffer("offsets", offsets(self.views, self.extra, self.view_codes).to(w.device))
        self.register_buffer("k", w.new_full((n,), 8. if spectrum else 7. if last else 9.))
        self.certify(margin)

    def bias_shift(self, offset):
        if self.route < 0:
            return offset[None] / self.terms
        # Tie one correction to the same word that selects its matrix.
        delta = offset.new_zeros((len(self.b), len(self.w), 1))
        delta[self.first:self.first+self.branches, :, 0] = offset.T
        return delta

    def discrete(self):
        s = torch.exp2(self.k)
        exact = self.w * s[:, None, None]
        w = rounded(exact)
        # Correct rounding around the observed mean input. Quantize every
        # token before summation. Add 0.5 LSB for nearest-integer output.
        off = ((exact-w)*self.center).sum(2) + s[:, None] * 0.5
        b = rounded(self.b*s[None, :, None] + self.bias_shift(off))
        return w, b, s

    @torch.no_grad()
    def certify(self, margin=0.0):
        for _ in range(11):
            w, b, _ = self.discrete()
            lo, hi, neg, pos = bounds(w, b, self.route)
            ok = ((lo >= -32768*(1-margin)) & (hi < 32768*(1-margin))
                  & (neg >= -65535) & (pos <= 65535)
                  & (w.abs().amax((1, 2)) <= 127))
            if ok.all():
                return
            self.k[~ok] -= 1
            assert self.k.min() >= 0, self.name
        raise ValueError("unable to certify " + self.name)

    def forward(self, x, y):
        w, b, s = self.discrete()
        if self.stem:
            t = F.linear(x, w.flatten(0, 1)).view(len(x), -1, self.side, self.side)
        else:
            x = shifted(x, self.step) if self.step else x
            if self.route >= 0:
                bank = w.transpose(0,1)[y[:,self.route]]
                t = torch.bmm(bank, x.flatten(2)).reshape(len(y),-1,self.side,self.side)
            else:
                t = F.conv2d(x, w[:, 0, :, None, None])
        if self.has_words:
            t = t + b[y + self.offsets].sum(1).reshape_as(t)
        else:
            t = t + b.view(1, -1, 1, 1)
        t = t / s.view(1, -1, 1, 1)
        t = (t + (t.floor()-t).detach()).clamp(0, self.levels)
        if self.up:
            t = F.pixel_shuffle(t, self.growth)
        return t

    @torch.no_grad()
    def write(self, output):
        self.certify()
        w, b, s = self.discrete()
        w, b = w.long(), b.long()
        lo, hi, neg, pos = bounds(w, b, self.route)
        assert lo.min() >= -32768 and hi.max() <= 32767
        assert neg.min() >= -65535 and pos.max() <= 65535
        # Move the minimum of the last two factors into the first.
        # Every summand fits an unsigned lane, as does the full sum.
        if hasattr(self,"narrow"):
            # The signed base includes every subtracted group minimum.
            # Shifting that group by the zero point restores unsigned lanes.
            b=b.clone()
            groups=b.split(self.sizes,0)
            groups[self.narrow["anchor"]].add_(32768)
        elif self.has_words:
            a, *rest = b.split(self.sizes, 0)
            minima = [v.amin(0) for v in rest]
            b = torch.cat([a+32768+sum(minima)] + [t-m for t, m in zip(rest, minima)], 0)
        else:
            b = b+32768
        assert b.min() >= 0 and b.max() <= 65535
        k = self.k.byte()
        output.extend(k.cpu().numpy().tobytes())
        if self.route >= 0:
            w = w.transpose(0,1).contiguous()
        output.extend(w.char().cpu().numpy().tobytes())
        output.extend(b.cpu().numpy().astype("<u2").tobytes())
        shape = dict(name=self.name, input=w.size(2), rows=len(self.k), side=self.side,
                     words=self.has_words, shift=self.step, shuffle=self.up, levels=self.levels)
        if self.route >= 0:
            shape["route"]=self.route
        if hasattr(self,"narrow"):
            shape["narrow"]=self.narrow
        if self.spectrum:
            shape["spectrum"]=self.spectrum
        if self.up and self.growth == 4:
            shape["growth"] = 4
        cert = dict(low=int(lo.min()), high=int(hi.max()), minDot=int(neg.min()),
                    maxDot=int(pos.max()), minK=int(k.min()), maxK=int(k.max()),
                    zeroWeights=int((w == 0).sum()), weights=w.numel())
        return shape, cert


class Packed(nn.Module):
    def __init__(self, teacher, means, margin=0.04):
        super().__init__()
        # Input and output of each block are in integer units.
        shape = teacher.shape
        s, n = shape.low, shape.channels[0]
        self.z = shape.z
        self.views = shape.views
        self.extra = shape.extra
        self.view_codes = shape.view_codes
        self.spectrum = shape.spectrum
        terms = len(dimensions(shape.views, shape.extra))
        hidden = LEVELS / CLIP
        stem = teacher.stem
        gain, offset = fold(stem.bn)
        w = stem.affine.weight.reshape(n, s*s, -1) * (hidden * gain[:, None, None] / NOISE_SCALE)
        b = stem.factors.grid.flatten(2) * gain[:, None] * hidden
        b = b + (hidden*offset[:, None] - w.sum(2)*NOISE_ZERO)/terms
        layers = [PackedLayer("stem", w.detach(), b.detach(), means[0], s, margin=margin)]
        for i, l in enumerate(teacher.layers):
            if l.last and shape.spectrum:
                gain=l.gain
                offset=l.mix.bias*gain+64
                self.register_buffer("matrix",l.matrix)
            elif l.last:
                gain = l.mix.bias.new_full((l.mix.out_channels,), 127.5)
                offset = (l.mix.bias+1)*127.5
            else:
                gain, offset = fold(l.bn, 4 if l.up else 1)
                gain, offset = gain*hidden, offset*hidden
            w = l.mix.weight.reshape(-1, len(gain), l.d).transpose(0,1) * (gain[:, None, None] / hidden)
            if l.last and shape.coupled:
                from coupled import expand, preserve
                basis = w.detach().clone()
                w = expand(w)
                offset = expand(l.mix.bias)*127.5 + 127.5
            b = offset[None, :, None]
            if l.factors is not None:
                grid = l.factors.effective()
                if l.up:
                    grid = F.pixel_unshuffle(grid,2)
                b = b/terms + grid.flatten(2)*gain[:, None]
            layers.append(PackedLayer(f"block{i}", w.detach(), b.detach(), means[i+1], l.size,
                                      l.shift, l.up, l.last, margin=margin,
                                      spectrum=shape.spectrum if l.last else (), growth=getattr(l,"growth",2),
                                      route=getattr(l,"route",-1)))
            if l.last and shape.coupled:
                preserve(layers[-1], basis)
        self.layers = nn.ModuleList(layers)

    def raw(self,x,y):
        y=conditioned(y,x,self.view_codes,NOISE_ZERO)
        for layer in self.layers:
            x = layer(x, y)
        return x

    def forward(self, x, y):
        x=self.raw(x,y)
        if self.spectrum:
            from spectral import rgb_of
            return (rgb_of(x-64,self.matrix)+1)*127.5
        return x

    def export(self, path):
        output = bytearray(noise_lut().byte().numpy().tobytes())
        shapes, ranges = zip(*(l.write(output) for l in self.layers))
        log = json.dumps(shapes, separators=(",", ":")).encode()
        signature = b"SCF5" if self.view_codes == 4 else b"SCF4" if any("route" in s for s in shapes) else b"SCF3" if self.extra else b"SCF2" if self.views else b"SCF1"
        raw = signature + struct.pack("<I", len(log)) + log + output
        path.write_bytes(zlib.compress(raw, 9))
        return dict(layers=shapes, certificate=ranges, sha256=hashlib.sha256(raw).hexdigest(),
                    raw=len(raw), bytes=path.stat().st_size)


@torch.no_grad()
def validate(teacher, student, z, y, path):
    a = teacher((z - NOISE_ZERO)/NOISE_SCALE, y)
    b = student(z, y) / 127.5 - 1
    panel(torch.stack((a, b), dim=1).flatten(0, 1), 8, path, scale=2 if a.shape[-1] == 64 else 1)
    err = (a-b).abs()*127.5
    return {"mae": float(err.mean()), "worst": float(err.mean((1, 2, 3)).max()),
            "p99": float(torch.quantile(err.flatten(), 0.99))}


def quantize(args):
    torch.manual_seed(1742)
    torch.set_num_threads(5)
    device = args.device
    # Keep exact integer-valued intermediates during validation.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(args.out or args.source).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    teacher, record = load_generator(args.source, device)
    teacher.requires_grad_(False)
    assert args.face_weight >= 0 and (args.recover or not args.face_weight)
    means = calibrate(teacher, device, args.batches, keep_bn=args.keep_bn)
    student = Packed(teacher, means, args.margin)
    if args.projection is not None:
        assert teacher.shape.coupled and args.rounding is not None
        assert not args.tune and not args.prune
    if args.prune:
        assert not teacher.shape.routes, "Use training sparsity for routed layers"
        from prune import prune
        prune(teacher, student, args.prune, args.margin)
    fixed, y = samples(teacher.shape.z, device, views=teacher.shape.views, extra=teacher.shape.extra)
    fixed = (fixed * NOISE_SCALE + NOISE_ZERO).round()
    print("initial", validate(teacher, student, fixed, y, root / "original.png"), flush=True)
    if args.tune:
        # The discrete network learns from the original, using only training
        # prompts. This introduces no new model inputs or templates.
        labels = training_labels(teacher.shape.views, device, teacher.shape.extra)
        lut = noise_lut().float().to(device)
        opt = torch.optim.Adam([
            {"params": [l.w for l in student.layers], "lr": 0.00008},
            {"params": [l.b for l in student.layers], "lr": 0.003},
        ], fused=device == "cuda")
        start = time.monotonic()
        for i in range(args.tune):
            z = noise(64, student.z, device, lut)
            prompt = labels[torch.randint(len(labels), (64,), device=device)]
            target = teacher((z-NOISE_ZERO)/NOISE_SCALE, prompt)*127.5 + 127.5
            pred = student(z, prompt)
            loss = F.l1_loss(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (i+1) % 250 == 0:
                for layer in student.layers:
                    layer.certify()
                print(i+1, float(loss.detach()), round(time.monotonic()-start, 2), flush=True)
            if i == int(args.tune*0.8):
                for group in opt.param_groups:
                    group["lr"] *= 0.2
    fit = None
    packing = []
    pack = None
    if args.pack_first:
        from narrow import compact
        assert args.compact and args.refit
        adjustable = [l for l in student.layers if l.has_words]
        assert len(adjustable)==len(args.compact)
        steps = dict(zip(adjustable,args.compact))
        def pack(layer):
            if steps.get(layer):
                record = compact(layer,steps[layer])
                if record:
                    packing.append(record)
    if args.row_budget is not None:
        assert args.refit and not teacher.shape.routes and args.row_budget>=0
    if args.impact:
        assert args.refit and (student.spectrum or teacher.shape.coupled) and args.row_budget is not None
    if args.refit:
        from refit import calibrate_filters
        assert args.rounding is not None and not args.prune and not args.tune
        fit = calibrate_filters(teacher, student, args.refit, args.rounding, args.margin, args.refit_batches, pack, args.row_budget, args.impact)
    if args.rounding is not None and args.dct_budget is None:
        from rounding import refine
        print("rounding", refine(teacher, student, args.rounding, projection=args.projection, head_only=bool(args.refit)), flush=True)
    if args.compact and not args.pack_first:
        from narrow import compact_all
        packing = compact_all(student,args.compact)
    if packing:
        print("word packing",packing,flush=True)
    dct = None
    if args.dct_budget is not None:
        from dct_fit import optimize
        assert args.refit and student.spectrum and not args.tune
        dct = optimize(teacher, student, args.refit_batches, args.dct_budget)
        print("JPEG projection", dct, flush=True)
    recovery = None
    if args.recover:
        from recovery import recover
        assert (dct is not None or args.projection is not None) and args.pack_first and all(x==-1 for x in args.compact)
        recovery = recover(teacher,student,args.recover,face_weight=args.face_weight)
        print("intercept calibration",recovery,flush=True)
    dest = Path(args.out) if args.out else root / "model.bin"
    meta = student.export(dest)
    meta.update(training=record["args"], rounds=record["args"]["rounds"], samples=record["samples"],
                step=record["step"], sampleDigest=record["digest"], tune=args.tune, prune=args.prune, rounding=args.rounding,
                margin=args.margin, batches=args.batches, device=args.device, projection=args.projection,
                sourceSHA256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
                eyeAnnotations=record.get("eyeAnnotations"), alignment=record.get("alignment"),
                parent=record.get("parent"), refinement=record.get("refinement"), refit=args.refit, refitBatches=args.refit_batches if fit else None,
                fit=fit)
    if packing:
        meta["compact"] = packing
        meta["packFirst"] = args.pack_first
    if args.row_budget is not None:
        meta["rowBudget"]=args.row_budget
    if dct is not None:
        meta["dctFit"] = dct
    if args.impact:
        meta["impact"]=args.impact
    if recovery:
        meta["recovery"]=recovery
    if args.keep_bn:
        meta["keepBN"]=True
    if "faceAnnotations" in record:
        meta["faceAnnotations"]=record["faceAnnotations"]
    if "nativeDigest" in record:
        meta["nativeDigest"] = record["nativeDigest"]
    meta["validation"] = validate(teacher, student, fixed, y, root / "calibrated.png")
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
    print("exported", meta["bytes"], meta["sha256"], meta["validation"], flush=True)
    # Independent fixtures for the JS runtime. All prompts here are seen.
    with torch.no_grad():
        rgb = student.raw(fixed, y).byte().permute(0, 2, 3, 1).contiguous()
        path = dest.with_suffix(".fixture.dct" if student.spectrum else ".fixture.rgb")
        path.write_bytes(rgb.cpu().numpy().tobytes())
        path.with_suffix(".json").write_text(json.dumps({"noise": fixed.long().tolist(), "y": y.tolist()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batches", type=int, default=48)
    parser.add_argument("--margin", type=float, default=0.04)
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--rounding", type=float, help="coordinate descent, optional cost per nonzero")
    parser.add_argument("--projection", type=float, help="joint cost per shared detail/color term")
    parser.add_argument("--keep-bn",action="store_true",help="Target the exact evaluation weights of the checkpoint")
    parser.add_argument("--face-weight",type=float,default=0.,help="Extra precision for central face regions during recovery")
    parser.add_argument("--refit", type=float, nargs="+", help="Re-fit each hidden layer at target sparsity against its quantized inputs")
    parser.add_argument("--refit-batches", type=int, default=48)
    parser.add_argument("--prune", type=float, nargs="+")
    parser.add_argument("--compact",type=int,nargs="+",help="Per-layer exponent for byte-wide word deltas, 0 disables, -1 uses adaptive integer units")
    parser.add_argument("--pack-first", action="store_true",help="Refit each stage after packing its predecessors")
    parser.add_argument("--row-budget",type=float,help="Redistribute hidden row precision at a relative error budget")
    parser.add_argument("--dct-budget",type=float,help="Additional RMS error budget for adaptive spectral filters")
    parser.add_argument("--impact",type=float,default=0.,help="Fraction of hidden cost weighted by output sensitivity, 0 to 1")
    parser.add_argument("--recover",type=int,default=0,help="Optimize word intercepts after packing with integer filters fixed")
    quantize(parser.parse_args())
