"""Fit a three-channel progressive JPEG decoder to Prism's training split.

The network predicts 256 luminance and 128 chroma DC coefficients, each
with its own signed projection. Light-dependent DCT scales share the AC
detail coefficients across 32,768 inputs. No per-seed images are used.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d
from codec import codes, dct, header, histogram, suffix, zig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "student"))
import samples

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "tmp" / "jpeg"
FIELD = CACHE.parent / "delta" / "field.npz"
PALETTES = json.loads((HERE.parents[1] / "prism" / "palettes.json").read_text())
RGB = np.array([x for x in PALETTES if x], "f8").reshape(60, 4, 256, 3)
YCC = RGB @ np.array(
    [[0.299, -0.168736, 0.5], [0.587, -0.331264, -0.418688], [0.114, 0.5, -0.081312]]
)
FREQ = zig // 8 + zig % 8
QY = (6 + np.minimum(9, (FREQ * 3 + 2) // 4)).astype("i4")
QY[0] = 26
QC = (10 + np.minimum(10, FREQ * 3 // 2)).astype("i4")
QC[0] = 8


def color_fit(target, steps=QC):
    # Least squares factorization across lighting conditions, one gain
    # per frequency. The 8-bit gains live in standard JPEG DQT markers.
    norm = np.sqrt(np.square(target).mean((0, 3)))
    quant = np.rint(norm / np.maximum(norm.mean(0, keepdims=True), 0.001) * steps)
    quant = np.clip(quant, 1, 45)
    for step in range(4):
        fit = (target * quant[None, :, :, None, :]).sum(1) / np.square(quant).sum(0)[
            None, :, None, :
        ]
        fit = np.rint(fit).astype("i4")
        if step == 3:
            break
        denominator = np.square(fit.astype("f8")).sum((0, 2))
        update = (fit[:, None] * target).sum((0, 3)) / np.maximum(1, denominator)
        quant = np.where(denominator > 0, update.round().clip(1, 45), quant)
    return fit, quant.astype("i4")


def project(mu, theme):
    palette = YCC[theme]
    # The teacher has four luminance curves. Fit the common plane under
    # their mean. The palette integral models the variation during fitting.
    yoff = np.mean(palette[:, :, 0] - np.arange(256), 0)
    bins = mu.round().clip(0, 255).astype("i4")
    y = dct(mu + yoff[bins] - 128.0)
    yq = np.rint(y / QY).astype("i4")
    colors = gaussian_filter1d(palette[:, :, 1:], 18, axis=1, mode="nearest")
    target = colors[:, bins].transpose(1, 0, 2, 3, 4)
    target = target.reshape(16, 4, 64, 2, 64, 2, 2).mean((3, 5))
    coeff = dct(target.transpose(0, 1, 4, 2, 3).reshape(-1, 64, 64)).reshape(
        16, 4, 2, 64, 64
    )
    cc, quant = color_fit(coeff)
    return yq, cc, quant


def latent(seeds, channels=12):
    table = (
        np.fromfile(samples.ROOT / "prism" / "a" / "model.bin", "u1", 256).astype("i4")
        - 32
    )
    state = seeds.astype("i8") & 65535
    terms = []
    for j in range(channels + 2):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        if j >= 2:
            terms.append(table[state >> 24])
    return np.stack(terms, axis=-1)


def chroma(index, quant, targets, seeds):
    # Fitting five nuisance features reduces bias in the first seven.
    # Only those seven features are retained by the integer decoder.
    light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
    x = latent(seeds)
    basis = np.column_stack([np.ones(len(x)), x])
    colors = YCC[index // 16].astype("f4")[light[:, None, None], targets, 1:]
    mean = colors.reshape(len(x), 8, 16, 8, 16, 2).mean((2, 4)).reshape(len(x), 64, 2)
    layers = []
    for j in range(2):
        step = quant[light, j, 0, None] / 8
        layers.append((np.linalg.pinv(basis * step) @ mean[:, :, j])[:8])
    return np.column_stack(layers), mean


def verify_ranges(bias, weights, adjust, repairs=0):
    assert repairs <= 24
    corrected = 0
    # The difference of two rounded projections is bounded by the
    # ceiling of the real difference. Use exact latent values only at
    # sites where the independent [-32,32] interval does not suffice.
    tests = [latent(np.arange(b << 15, (b + 1) << 15), 7) for b in range(2)]
    intervals = exact = 0
    peak = 0
    for j, (begin, end) in enumerate(((0, 256), (256, 320), (320, 384))):
        base = bias[:, begin:end]
        w = weights[:, :, begin:end]
        d = np.diff(base, axis=1, prepend=0)
        assert np.abs(d).max() <= 127
        for i in range(len(d)):
            assert np.abs(d[i, 0] + adjust[i, :, j]).max() <= 127
        radius = (np.abs(np.diff(w, axis=2, prepend=0)).sum(1) + 3) // 4
        bound = np.abs(d) + radius
        bound[:, 0] += np.abs(adjust[:, :, j]).max(1)
        intervals += bound.size
        for i, t in zip(*np.nonzero(bound > 127)):
            noise = tests[i & 1]
            new = base[i, t] + (noise @ w[i, :, t] + 64) // 128
            if t:
                old = base[i, t - 1] + (noise @ w[i, :, t - 1] + 64) // 128
                vmax = np.abs(new - old).max()
            else:
                vmax = np.abs(new[:, None] + adjust[i, :, j]).max()
            if vmax > 127:
                # Move neighbouring slopes slightly closer. This keeps
                # the two AC fields intact. Recheck both neighbours after
                # every pass, including the positions bridging two rows.
                index = slice(max(t - 1, 0), t + 1)
                pair = w[i, :, index]
                center = pair.mean(1, keepdims=True) if t else 0
                pair[:] = np.rint(
                    center
                    + (pair - center)
                    * min(0.94, (126 - abs(d[i, t])) / (vmax - abs(d[i, t])))
                )
                corrected += 1
            bound[i, t] = vmax
            exact += 1
        peak = max(peak, bound.max())
    if corrected:
        print("Adjusted", corrected, "DC pairs", flush=True)
        return verify_ranges(bias, weights, adjust, repairs + 1)
    print("Certified", intervals, "DC sites,", exact, "exact intervals, bound", peak)


def fit(source):
    params = np.load(source)
    field = params["dense_mu"]
    coefficients = params["dense_weights"].astype("f8")
    plan = samples.inputs()
    teacher = samples.data()
    assert (
        hashlib.sha256(teacher).hexdigest()
        == json.loads((HERE.parent / "fixtures.json").read_text())["teacher"]
    )
    terms = [project(field[16 * i : 16 * i + 16], i) for i in range(60)]
    ys, cs, scales = zip(*terms)
    y = np.concatenate(ys)
    c = np.concatenate(cs)
    intercept = np.empty((960, 384), "i4")
    weights = np.empty((960, 7, 384), "i4")
    adjust = np.empty((960, 4, 3), "i4")
    for i in range(960):
        seeds = plan[i, : samples.TRAIN, 1]
        quant = scales[i // 16]
        x, means = chroma(i, quant, teacher[i, : samples.TRAIN], seeds)
        intercept[i, :256] = y[i, :, 0]
        intercept[i, 256:] = np.rint(x[0])
        wt = np.column_stack([coefficients[i] * (8 / 26), x[1:]])
        weights[i] = np.rint(wt * 128).clip(-128, 127)
        weights[i, 6] = weights[i, 6].clip(-32, 31)
        # Per-light intercepts require only a first-difference correction
        # in each scan. Estimate them from the training examples alone.
        light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
        pred = intercept[i] + (latent(seeds, 7) @ weights[i] + 64) // 128
        yoff = YCC[i // 16, :, :, 0] - np.arange(256)
        for level in range(4):
            ok = light == level
            adjust[i, level, 0] = np.rint((yoff[level] - yoff.mean(0)).mean() / 3.25)
            for j in range(2):
                target = means[ok, :, j] * 8 / quant[level, j, 0]
                adjust[i, level, j + 1] = np.rint(
                    np.mean(target - pred[ok, 256 + 64 * j : 320 + 64 * j])
                )
        if (i + 1) % 96 == 0:
            print(i + 1, "of 960", flush=True)
    verify_ranges(intercept, weights, adjust)
    assert np.max(np.abs(intercept)) < 128 and np.max(np.abs(adjust)) < 128
    return weights, intercept, adjust, y, c, scales


def produce(source, output, verify=True):
    weights, intercept, adjust, y, c, scales = fit(source)
    hist = histogram(y) + histogram(c[:, 0]) + histogram(c[:, 1])
    book = codes(hist)
    heads = [header(QY, qb, qr, book) for table in scales for qb, qr in table]
    assert len(heads) == 240 and all(len(x) == 456 for x in heads)
    ends = [suffix((row, *color), book) for row, color in zip(y, c)]
    lengths = np.asarray(list(map(len, ends)), "<u2")
    print(
        "bytes",
        lengths.min() + 860,
        int(lengths.mean()) + 860,
        lengths.max() + 860,
        flush=True,
    )
    assert max(map(len, ends)) < 9000
    raw = (
        b"SCJ2"
        + weights.astype("i1").tobytes()
        + intercept.astype("i1").tobytes()
        + adjust.astype("i1").tobytes()
        + b"".join(heads)
        + lengths.tobytes()
        + b"".join(ends)
    )
    sha = hashlib.sha256(raw).hexdigest()
    print("raw", sha, len(raw))
    if verify:
        assert (
            sha == json.loads((HERE.parent / "fixtures.json").read_text())["jpegModel"]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    packed = zlib.compress(raw, 9)
    output.write_bytes(packed)
    print("packed", len(packed), output)
    return sha


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--field", type=Path, default=FIELD)
    cli.add_argument("--out", type=Path, default=CACHE / "jpeg.bin")
    args = cli.parse_args()
    produce(args.field, args.out)
