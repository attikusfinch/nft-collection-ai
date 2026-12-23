"""Integer coordinate search. Optimise the actual 8-bit predictions on training seeds only."""
import argparse
from pathlib import Path

import numpy as np
import torch as t
from samples import CACHE, TRAIN, inputs, data
from train import D, groups, noise
from transform import ac, split, outer


def fit_batch(codes, basis, z, target, rounds):
    field = ((z @ basis + 8)/16).floor().clamp(-128, 127)
    widths = codes.new_tensor([8, 5, 5, 3, 3, 4, 4, 5, 3, 2, 4])
    low = -(2 ** (widths - 1))
    low[0], low[-1] = 0, 0
    high = low + 2 ** widths - 1

    def loss(c, shapes):
        dc, gain = c[..., 0]*16 + 2064, c[..., -1]
        pred = (dc[:, None] + gain[:, None]*field)//32
        err = (pred[..., None] + shapes[:, None])*2 - 128
        err.clamp_(0, 255).sub_(target).abs_()
        score = err.mean((1, 3)) + .035*err.square_().mean((1, 3))
        # Check both endpoints of the hidden activation, including seeds
        # that are absent from the training and evaluation sets.
        within = (dc + 32*shapes.amin(-1) >= 128*gain) & (dc + 32*shapes.amax(-1) + 127*gain <= 8191)
        return t.where(within, score, float("inf"))

    shapes = ac(codes)
    best = loss(codes, shapes)
    assert t.isfinite(best).all()

    def accept(candidate, s):
        nonlocal codes, best
        score = loss(candidate, s)
        codes = t.where((score < best).unsqueeze(-1), candidate, codes)
        best = t.minimum(best, score)

    # DC and gain interact with clipping. Optimise them jointly, including
    # predictions which land exactly on a display quantisation boundary.
    anchor = codes
    for dg in (0, -1, 1):
        for dx in (0, -1, 1, -2, 2):
            if not (dg or dx):
                continue
            q = anchor.clone()
            q[..., 0] += dx
            q[..., -1] += dg
            accept(q.clamp(low, high), shapes)

    for _ in range(rounds):
        for i in (7, 5, 6, 8, 9, 1, 2, 3, 4, 0, 10):
            anchor = codes
            for sign in (-1, 1):
                q = anchor.clone()
                q[..., i] += sign
                if i in (1, 2):
                    # Keep the outer slope stationary while adjusting the inner.
                    q[..., i+2] += outer(anchor[..., i]) - outer(q[..., i])
                q = q.clamp(low, high)
                accept(q, ac(q))
    return codes


def refine(model, dest, rounds):
    t.backends.cuda.matmul.fp32_precision = "ieee"
    samples = inputs()
    np.testing.assert_array_equal(np.load(CACHE / "inputs.npy"), samples)
    z = noise(samples[:, :TRAIN])
    batch = data()
    fit = np.load(model)
    codes = t.tensor(fit["codes"], device=D).float()
    weights = t.tensor(fit["weights"], device=D).float()
    for i in range(0, len(samples), 10):
        ix = slice(i, i+10)
        target = split(t.tensor(batch[ix, :TRAIN], device=D).float())
        codes[ix] = fit_batch(codes[ix], weights[groups()[ix]], z[ix], target, rounds)
        if (i+10) % 160 == 0:
            print("refined", i+10, "of", len(samples), flush=True)
    np.savez(dest, codes=codes.short().cpu().numpy(), weights=fit["weights"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=Path, default=CACHE / "fit.npz")
    p.add_argument("--out", type=Path, default=CACHE / "refined.npz")
    p.add_argument("--rounds", type=int, default=1)
    args = p.parse_args()
    refine(args.fit, args.out, args.rounds)
