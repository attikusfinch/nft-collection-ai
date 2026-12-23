"""Fold the last spatial upsample into a smaller 128px JPEG projection.

For a 32x32 hidden plane, each group of four sites becomes four channels
on a 16x16 grid. A one-site shift crosses the boundary on only two of the
four sites. Group the crossing channels by direction and keep the rest
local. The full-width hidden transform is exact, including zero padding.
The nonlinear RGB projection is replaced by a learned spectral one.
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256

import torch
from torch.nn import functional as F

from data import training_labels, samples, panel
from network import (
    Generator,
    shifted,
    noise_lut,
    NOISE_ZERO,
    NOISE_SCALE,
    load_generator,
    conditioned,
)
from spectral import project_filters, layout
from train import save_atomic
from vocabulary import CACHE


def positions(d, shift):
    assert d % shift == 0 and shift == 8
    groups = [[] for _ in range(5)]
    offsets = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
    for channel in range(d):
        j = min(channel // (d // shift), 4)
        dr, dc = offsets[j]
        for dest in range(4):
            r, c = divmod(dest, 2)
            r += dr
            c += dc
            cross = r < 0 or c < 0 or r >= 2 or c >= 2
            origin = 2 * (r % 2) + c % 2
            groups[j if cross else 4].append((4 * channel + origin, 4 * channel + dest))
    assert [len(g) for g in groups] == [d // 4] * 4 + [3 * d]
    before, after = zip(*(v for group in groups for v in group))
    assert sorted(before) == sorted(after) == list(range(d * 4))
    return torch.tensor(before), torch.tensor(after)


@torch.no_grad()
def hidden(source, target, ids):
    # Each of the four phases used the same normalization after shuffle.
    # Copy its statistics once per selected phase to move it before shuffle.
    assert source.up and not target.up and source.shift == target.shift
    assert source.branches == target.branches == 1
    target.mix.weight.copy_(source.mix.weight[ids])
    if source.factors is not None:
        grids = F.pixel_unshuffle(source.factors.grid, 2)
        target.factors.grid.copy_(grids[:, ids])
    for key in ("weight", "bias", "running_mean", "running_var"):
        getattr(target.bn, key).copy_(getattr(source.bn, key)[ids // 4])
    target.bn.num_batches_tracked.copy_(source.bn.num_batches_tracked)


def select(h, cross, importance, width):
    """Remove one input at a time by its total weighted loss over all
    output bands, compensating the remaining filters after every removal.
    The five independent quotas are determined by the TVM shift operation.
    The final coordinate is the shared intercept and can never be removed.
    """
    d = len(h) - 1
    assert d % 16 == 0 and 16 <= width <= d and width % 4 == 0
    step = width // 16
    keep = torch.ones(d + 1, dtype=torch.bool)
    q = d // 16
    ids = [slice(j * q, (j + 1) * q) for j in range(4)] + [slice(4 * q, d)]
    limits = [step] * 4 + [width - 4 * step]
    inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    coeff = inv @ cross
    for _ in range(d - width):
        price = ((coeff * importance) ** 2).sum(1) / inv.diag().clamp_min(1.0e-18)
        price[~keep] = torch.inf
        price[-1] = torch.inf
        for key, n in zip(ids, limits):
            if int(keep[key].sum()) == n:
                price[key] = torch.inf
        k = price.argmin()
        assert torch.isfinite(price[k])
        column = inv[:, k].clone()
        factor = column / column[k]
        coeff = coeff - factor[:, None] * coeff[k]
        inv -= factor[:, None] * column
        keep[k] = False
    assert [int(keep[key].sum()) for key in ids] == limits
    # Re-solve on the selected support to avoid any accumulated downdate error.
    w = torch.linalg.solve(h[keep][:, keep], cross[keep])
    return torch.where(keep[:-1])[0], w


@torch.no_grad()
def adapt(parent, width=64, spec=(36, 10), batches=24, batch=32):
    shape = parent.shape
    assert shape.coupled and not shape.routes and shape.extra
    assert 8 < sum(spec) < 128 and len(spec) == 2
    device = next(parent.parameters()).device
    assert device.type == "cpu"
    before, after = positions(shape.channels[-1], shape.shift)
    d = len(before)
    new_shape = replace(
        shape,
        channels=(*shape.channels[:-1], width),
        coupled=False,
        wide=False,
        spectrum=tuple(spec),
        head_shift=16,
    )
    g = Generator(new_shape).eval()
    g.stem.load_state_dict(parent.stem.state_dict())
    for layer, old in zip(g.layers[:-2], parent.layers[:-2]):
        layer.load_state_dict(old.state_dict())
    last = g.layers[-1]
    assert last.size == 16 and last.d == width
    labels = training_labels(True, device, True)
    table = (noise_lut().float() - NOISE_ZERO) / NOISE_SCALE
    filters = project_filters(spec)
    cov = torch.zeros(d + 1, d + 1, dtype=torch.float64)
    cross = torch.zeros(d + 1, last.n, dtype=torch.float64)
    for _ in range(batches):
        z = table[torch.randint(256, (batch, shape.z))]
        y = labels[torch.randint(len(labels), (batch,))]
        y = conditioned(y,z,shape.view_codes)
        a = parent.stem(z, y)
        for layer in parent.layers[:-1]:
            a = layer(a, y)
        features = F.pixel_unshuffle(shifted(a, shape.shift), 2)[:, after]
        rgb = parent.layers[-1](a, y)
        target = (
            F.conv2d(rgb * 127.5 - 0.5, filters, stride=8).clamp(-64, 63)
            / last.gain[None, :, None, None]
        )
        t = target.permute(0, 2, 3, 1).reshape(-1, last.n).double()
        x = F.pad(
            features.permute(0, 2, 3, 1).reshape(-1, d), (0, 1), value=1.0
        ).double()
        cov += x.T @ x
        cross += x.T @ t
    cov.diagonal().add_(cov.trace() * (0.00012 / (d + 1)))
    scale = torch.tensor(
        [q * (1.0, 1.04, 0.91)[k] * (1 + 0.008 * f) for k, f, q in layout(spec)]
    )
    subset, w = select(cov, cross, scale * last.gain, width)
    hidden(parent.layers[-2], g.layers[-2], before[subset])
    last.mix.weight.copy_(w[:-1].T[:, :, None, None])
    last.mix.bias.copy_(w[-1])
    return g, subset


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    folder = CACHE / args.name
    folder.mkdir(exist_ok=True, parents=True)
    src = CACHE / args.source
    parent, state = load_generator(src)
    g, subset = adapt(parent, args.width, args.bands, args.batches, args.batch)
    fixed = samples(g.shape.z, "cpu", views=True, extra=True)
    ref = parent(*fixed)
    fake = g(*fixed)
    assert ref.shape == fake.shape
    panel(torch.stack([ref, fake], 1).flatten(0, 1), 8, folder / "initial-pairs.png")
    mae = float((ref - fake).abs().mean() * 127.5)
    cfg = {**state["args"], "fold": vars(args)}
    info = dict(
        step=0,
        args=cfg,
        shape=asdict(g.shape),
        generator=g.state_dict(),
        digest=state["digest"],
        samples=state["samples"],
        eyeAnnotations=state["eyeAnnotations"],
        parent=dict(
            source=sha256(src.read_bytes()).hexdigest(),
            step=state["step"],
            refinement=state.get("refinement"),
            initialMAE=mae,
            subset=subset.tolist(),
        ),
    )
    save_atomic(info, folder / "initial.pt")
    print(
        args.name,
        "folded JPEG",
        g.shape.spectrum,
        "width",
        args.width,
        "initial MAE",
        mae,
        g.cost(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--bands", type=int, nargs=2, default=(36, 10))
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=34915)
    main(parser.parse_args())
