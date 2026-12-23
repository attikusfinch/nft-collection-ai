"""Train on 256 Prism outputs per pose. Reserve validation and edition inputs.

The seven-input DC field is derived from Delta's regression and the original
JPEG student's chroma fit. Both inputs are training artifacts. A separate
rate-distortion pass encodes the shared high frequencies.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from projection import Q, Y, UV, bank, calibrate, expand, fit_basis, response

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "tmp" / "jpeg32"
sys.path.insert(0, str(HERE.parent / "jpeg"))
import codec  # noqa: E402
import train as teacher  # noqa: E402
import measure as reference  # noqa: E402

INPUTS = HERE.parent / "fixtures.json"
CHANNELS = (slice(0, 256), slice(256, 320), slice(320, 384))


def static(field):
    # Preserve detail under all four lighting curves. The luma map is
    # fitted before rounding and the chroma components after subsampling.
    y = []
    chroma = []
    for o, row in enumerate(field.reshape(60, 16, 128, 128)):
        lut = teacher.YCC[o]
        bins = row.round().clip(0, 255).astype("i4")
        offset = lut[:, :, 0].mean(0) - np.arange(256)
        y.append(codec.dct(row - 128 + offset[bins]))
        colors = gaussian_filter1d(lut[:, :, 1:], 10, axis=1, mode="nearest")
        image = colors[:, bins].reshape(4, 16, 64, 2, 64, 2, 2).mean((3, 5))
        dct = codec.dct(image.transpose(1, 0, 4, 2, 3).reshape(-1, 64, 64))
        chroma.append(dct.reshape(16, 4, 2, 64, 64))
    return np.concatenate(y), np.concatenate(chroma)


def train_field(y, field, basis, old, plan, samples):
    w, dc, shift, heads, _ = old
    masks = np.empty((960, 3, 384), "i4")
    base = np.empty((960, 384), "i4")
    adjust = shift.astype("i4")
    adjust[:, :, 0] = np.rint(adjust[:, :, 0] * 26 / Q)
    for pos in range(960):
        seeds = plan[pos]
        light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
        z = teacher.latent(seeds, 7)
        x = (z @ expand(basis[bank(pos)]).T + 32896) >> 8
        target = (y[pos, :, 0] + z @ (field[pos] * 8)) / Q
        masks[pos, :, :256], base[pos, :256] = calibrate(x[:, :256], target, Y)
        # Estimate chroma DC from actual RGB blocks. Regularize the
        # estimate with the previous smooth fit to avoid training noise.
        scale = np.repeat(heads[pos // 16, light][:, [90, 155]], 64, axis=1) / 8
        colors = teacher.YCC[pos // 16].astype("f4")[
            light[:, None, None], samples[pos], 1:
        ]
        mean = (
            colors.reshape(-1, 8, 16, 8, 16, 2)
            .mean((2, 4))
            .transpose(0, 3, 1, 2)
            .reshape(-1, 128)
        )
        quant = mean / scale - np.repeat(adjust[pos, light, 1:3], 64, axis=1)
        prior = dc[pos, 256:] + z @ w[pos, :, 256:] / 128
        target = 0.65 * quant + 0.35 * prior
        uv = np.tile(x[:, 256:], (1, 2))
        masks[pos, :, 256:], base[pos, 256:] = calibrate(uv, target, UV, scale**2)
        if (pos + 1) % 96 == 0:
            print("Fitted", pos + 1, "of 960 poses", flush=True)
    return masks, base, adjust


def violations(values, mask, bias, lighting, signs):
    # Each entry is a scalar DC *before* lighting. The first difference
    # of a scan includes its illumination offset. All later differences
    # are independent of lighting. Compute the integer feasible interval
    # for each edge, using exact co-occurrence only for uncertain pairs.
    lookup = response(np.arange(256)[:, None], mask, bias, signs)
    reach = (np.arange(256)[:, None] >= values.min(0)) & (
        np.arange(256)[:, None] <= values.max(0)
    )
    low = np.min(lookup, axis=0, where=reach, initial=1000)
    high = np.max(lookup, axis=0, where=reach, initial=-1000)
    lower, upper = -128 - low, 127 - high
    lower[0] = max(lower[0], -127 - lighting.min() - low[0])
    upper[0] = min(upper[0], 127 - lighting.max() - high[0])
    dmin = -127 - low[1:] + high[:-1]
    dmax = 127 - high[1:] + low[:-1]
    # Tighten only the sites where the independent intervals are loose.
    for i in np.where((lower > 0) | (upper < 0))[0]:
        exact = lookup[values[:, i], i]
        lower[i], upper[i] = -128 - exact.min(), 127 - exact.max()
        if i == 0:
            lower[i] = max(lower[i], -127 - lighting.min() - exact.min())
            upper[i] = min(upper[i], 127 - lighting.max() - exact.max())
    for j in np.where((dmin > 0) | (dmax < 0))[0]:
        delta = lookup[values[:, j + 1], j + 1] - lookup[values[:, j], j]
        dmin[j], dmax[j] = -127 - delta.min(), 127 - delta.max()
    bad = (lower > 0) | (upper < 0)
    edge = (dmin > 0) | (dmax < 0)
    bad[:-1] |= edge
    bad[1:] |= edge
    return np.flatnonzero(bad)


def refit(x, train_y, tags, b, m, ad):
    # Stable per-column gain curves. Tune just the columns where a raw
    # projection can exceed the JPEG limit, using actual reachable pairs.
    x255 = np.arange(256, dtype="i4")[:, None]
    old = b.copy()
    offsets = violations(x, m, old, ad, Y)
    if not len(offsets):
        return
    shifts = np.arange(1, 4)
    planes = ((np.arange(8)[:, None] >> np.arange(3)[::-1]) & 1) * (255 >> shifts)
    const = response(x255, planes.T, np.zeros(8, "i4"), Y)
    init = response(x255, m, old, Y)
    targets = np.unique(
        np.r_[np.maximum(0, offsets - 1), offsets, np.minimum(255, offsets + 1)]
    )
    seeds = tags & 32767
    groups = []
    for j in targets:
        if not groups or j > groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(j)
    # Viterbi recurrence. Each state selects one of the original learned
    # masks or eight smooth curves for a single DC value. Edges with
    # unencodable differences are forbidden, even on non-training inputs.
    for group in groups:
        prev = (
            np.zeros((32768, 1), "i2")
            if group[0] == 0
            else init[x[:, group[0] - 1], group[0] - 1, None].astype("i2")
        )
        errors = np.zeros(1)
        choices = []
        for j in group:
            tv = x[seeds, j]
            target = train_y[:, j, None]
            bias = np.rint((target - const[tv]).mean(0)).astype("i4")
            fields = np.column_stack([init[:, j], const + bias])
            vals = fields[x[:, j]].astype("i2", order="F")
            loss = np.mean((fields[tv] - target) ** 2, axis=0)
            valid = (vals.min(0) >= -128) & (vals.max(0) <= 127)
            if j == 0:
                valid &= (vals.min(0) + ad.min() >= -127) & (
                    vals.max(0) + ad.max() <= 127
                )
                costs = errors[None] + loss[:, None]
            else:
                diff = np.stack(
                    [abs(vals - p[:, None]).max(0) for p in prev.T], axis=-1
                )
                costs = errors[None] + loss[:, None] + np.where(diff <= 127, 0, np.inf)
            errors = np.where(valid, costs.min(1), np.inf)
            prev = vals
            choices.append((j, costs.argmin(1), bias))
        if group[-1] != 255:
            nx = group[-1] + 1
            after = init[x[:, nx], nx, None]
            errors[abs(prev - after).max(0) > 127] = np.inf
        assert np.isfinite(errors).any(), "No admissible sequence of gain curves"
        pick = errors.argmin()
        for j, idx, bias in reversed(choices):
            if pick:
                m[:, j] = planes[pick - 1]
                b[j] = bias[pick - 1]
            pick = idx[pick]


def certify(basis, masks, base, adjust, y, field, plan):
    original = masks.copy()
    for k in range(16):
        seeds = np.arange(32768) + 32768 * (k % 2)
        z = teacher.latent(seeds, 7)
        values = ((z @ expand(basis[k]).T + 32896) >> 8).astype("u1", order="F")
        for i in np.where(bank(np.arange(960)) == k)[0]:
            target = (y[i, :, 0] + teacher.latent(plan[i], 7) @ (field[i] * 8)) / Q
            refit(
                values[:, :256],
                target,
                plan[i],
                base[i, :256],
                masks[i, :, :256],
                adjust[i, :, 0],
            )
            for c, sl in enumerate(CHANNELS):
                v = values[:, :256] if c == 0 else values[:, 256:]
                bad = violations(
                    v,
                    masks[i, :, sl],
                    base[i, sl],
                    adjust[i, :, c],
                    Y if c == 0 else UV,
                )
                assert not len(bad), "Projection outside the certified JPEG interval"
    print(
        "Refitted",
        np.count_nonzero((masks != original).any(1)),
        "gain curves",
        flush=True,
    )
    assert np.abs(base).max() <= 254 and np.abs(adjust).max() < 128
    # Return the changed sites for optional contact sheets.
    return np.argwhere((masks != original).any(1))


def distil():
    src = np.load(teacher.FIELD)
    field = src["dense_weights"].astype("f8")
    _, old = reference.parse()
    teacher_data = reference.data()
    fixtures = json.loads(INPUTS.read_text())
    assert hashlib.sha256(teacher_data).hexdigest() == fixtures["teacher"]
    plan = reference.inputs()[:, : reference.TRAIN, 1]
    basis = fit_basis(field, old[0][:, :, 256:])
    y, chroma = static(src["dense_mu"])
    masks, base, adjust = train_field(
        y, field, basis, old, plan, teacher_data[:, : reference.TRAIN]
    )
    changed = certify(basis, masks, base, adjust, y, field, plan)
    np.save(CACHE / "corrected.npy", changed)
    return dict(basis=basis, masks=masks, base=base, adjust=adjust, y=y, chroma=chroma)


def encode(path, params):
    from detail import compress

    basis, masks, base, adjust = (
        params[k] for k in ("basis", "masks", "base", "adjust")
    )
    heads, ends = compress(params["y"], params["chroma"])
    lengths = np.array(list(map(len, ends)), "<u2")
    assert len(heads) == 240 and len(ends) == 960
    size = len(heads[0])
    assert size <= 381 and all(len(h) == size for h in heads)
    total = lengths + size + 404
    print("bytes", total.min(), int(total.mean()), total.max(), "header", size)
    raw = (
        b"SC32"
        + basis.astype("<i2").tobytes()
        + masks.astype("u1").tobytes()
        + base.astype("<i2").tobytes()
        + adjust.astype("i1").tobytes()
        + size.to_bytes(2, "little")
        + b"".join(heads)
        + lengths.tobytes()
        + b"".join(ends)
    )
    digest = hashlib.sha256(raw).hexdigest()
    packed = zlib.compress(raw, 9)
    print("model", digest, "bytes", len(raw), "packed", len(packed))
    path.write_bytes(packed)
    return digest


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "field.npz"
    if "--reuse-field" not in sys.argv:
        np.savez(path, **distil())
    if "--field-only" not in sys.argv:
        with np.load(path) as values:
            digest = encode(CACHE / "jpeg32.bin", values)
        assert digest == json.loads(INPUTS.read_text())["jpeg32Model"]
