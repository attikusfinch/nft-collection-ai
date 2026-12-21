"""Factorial supervision of the existing 6-bit spatial prior. Run from repo root."""

from pathlib import Path
import sys
import json
import math
import cv2
import numpy as np
import torch as t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "training"))
import train  # noqa: E402
from train import D, Layer, keys, tiles, Codec, nn, inputs  # noqa: E402


spec = [(1, 32, 128), (1, 128, 112), (10, 112, 4096)]


def controls():
    # First lookup selects a setting. The other lookup controls the light.
    # Keep all eight lanes unique for all 256 values.
    i = np.arange(256)
    tab = np.eye(8)[i // 32] * 50
    tab[:, :2] += np.stack([(i % 32) // 4, (i % 4) * 2], axis=1)
    return tab.astype("u1")


def materials(exclude=None):
    data = np.load(ROOT / "masks.npz")
    order = (
        np.array(json.loads(Path("prior.json").read_text()))
        .reshape(60, 32)[:, :16]
        .ravel()
    )
    assert np.array_equal(order, data["order"])
    x = np.load("pool.npz")["x"][order]
    a = data["masks"]
    bg, donors = [], []
    for offset in range(0, len(x), 48):
        # Spread out both the values and layout of the eight scene settings.
        candidates = []
        for y, m in zip(x[offset : offset + 48], a[offset : offset + 48]):
            remove = cv2.dilate((m > 48).astype("u1"), np.ones((7, 7), "u1"))
            clean = cv2.inpaint(y, remove, 4, cv2.INPAINT_TELEA)
            candidates.append(cv2.GaussianBlur(clean, (5, 5), 1.1))
        features = (
            np.stack(
                [
                    cv2.resize(y, (12, 12), interpolation=cv2.INTER_AREA)
                    for y in candidates
                ]
            )
            .reshape(48, -1)
            .astype(float)
        )
        quality = features.std(1) * 0.45 - 45 * (a[offset : offset + 48] > 128).mean(
            (1, 2)
        )
        valid = (a[offset : offset + 48] > 128).mean((1, 2))
        quality[valid < 0.14] -= 1000
        if exclude is not None:
            quality[exclude[offset : offset + 48]] = -np.inf
        picked = []
        for _ in range(8):
            dist = (
                np.sqrt(((features[:, None] - features[picked]) ** 2).mean(2)).min(1)
                if picked
                else 0
            )
            score = quality + dist
            score[picked] = -np.inf
            j = int(np.argmax(score))
            picked.append(j)
            donors.append(offset + j)
            bg.append(candidates[j])
    mask = np.stack(
        [
            cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), "u1")), (5, 5), 0.85)
            for m in a
        ]
    )
    # Weak/missing segmentation must not erase the subject.
    mask[(mask > 128).mean((1, 2)) < 0.055] = 0

    def to(u):
        return t.tensor(u, device=D).float()

    return to(x), to(mask) / 255, to(np.stack(bg)).view(20, 8, 128, 128), donors


def reserved(row, setting):
    # Latin block split. Each subject loses two settings, each setting loses 12 subjects per scene.
    return (row + row // 16 + setting) % 4 == 0


def visibility(alpha):
    # Keep the core intact even when a prop or the eyes were missed by saliency.
    v, u = t.meshgrid(*[t.linspace(-1, 1, 128, device=D)] * 2, indexing="ij")
    core = ((1.01 - (u.square() + 0.68 * v.square()).sqrt()) / 0.44).clamp(0, 1)
    return core + (1 - core) * (0.04 + 0.90 * alpha)


def compose(x, alpha, backgrounds, rows, settings):
    bg = backgrounds[rows // 48, settings]
    a = visibility(alpha[rows])
    return t.lerp(bg, x[rows], a)


@t.no_grad()
def prepare(exclude=None):
    x, alpha, bg, donors = materials(exclude)
    if exclude is None:
        Path(ROOT / "donors.json").write_text(json.dumps(donors))
    else:
        assert not exclude[donors].any()
        x[exclude] = 0
        alpha[exclude] = 0
    codec = Codec().to(D)
    codec.load_state_dict(t.load("codec.pt", weights_only=True))
    rows = t.arange(960, device=D)
    b = t.arange(8, device=D).expand(len(rows), 8)
    allowed = b[~reserved(rows[:, None], b)].view(len(rows), 6)
    target = []
    for r, setting in zip(rows.split(24), allowed.split(24)):
        y = compose(x, alpha, bg, r[:, None], setting)
        target.append(codec.encode(tiles(y / 127.5 - 1)).reshape(len(r), 6, 4096))
    return t.cat(target), allowed


def fit(steps, exclude=None, path=ROOT / "candidate.bin", shared=False):
    train.table = controls()
    mid, allowed = prepare(exclude)
    keep = t.ones((960, 1), device=D)
    if exclude is not None:
        keep[exclude] = 0
    t.manual_seed(765)
    t.backends.cuda.matmul.allow_tf32 = True
    layers = nn.ModuleList([Layer(*p, center=i == 2) for i, p in enumerate(spec)])
    with t.no_grad():
        layers[2].w.mul_(0.08)
        bias = mid.view(10, -1, 4096).mean(1)
        if exclude is not None:
            bias = (mid.mean(1) * keep).view(10, 96, -1).sum(1) / keep.view(
                10, 96, 1
            ).sum(1)
        layers[2].b.copy_(bias)
    base = inputs([(i, k << 15) for i, k in keys])[1][:, :16]
    if shared:
        from align import assignments

        # Relabel the training slots only. Missing indices are fixed points.
        base = base[assignments(exclude)]
    lut = t.tensor(train.table, device=D).float() / 63
    opt = t.optim.AdamW(layers.parameters(), lr=0.0016, fused=True, weight_decay=0.0001)
    weight = t.tensor([1, 0.29, 0.29, 0.13], device=D).repeat(1024)
    rows = t.arange(960, device=D)
    axis = t.linspace(-1, 1, 32, device=D)
    v, u = t.meshgrid(axis, axis, indexing="ij")
    pos = t.arange(8, device=D) * math.pi / 4
    lights = (
        0.065 * (pos.cos()[:, None] * u.flatten() + pos.sin()[:, None] * v.flatten())
    ).repeat_interleave(4, dim=1)
    lights[:, 1::4] = lights[:, 2::4] = lights[:, 3::4] = 0

    # Force the two paths to stay disjoint during optimization and export.
    @t.no_grad()
    def partition():
        a, b = layers[0].w[0], layers[1].w[0]
        a[:112, 16:24].zero_()
        a[112:, 2:16].zero_()
        a[112:, 24:].zero_()
        b[:98, 112:].zero_()
        b[98:, :112].zero_()
        if shared:
            # 32 pose features common to all coats, 66 detail features, 14 setting features.
            a[:42, 2:5].zero_()
            b[:32, 42:].zero_()

    partition()
    for it in range(steps):
        q = min(1, max(0, (it / steps - 0.38) / 0.42))
        opt.param_groups[0]["lr"] = (
            0.000006 + 0.002 * (1 + math.cos(math.pi * it / steps)) / 2
        )
        j = t.randint(6, (960,), device=D)
        b = allowed[rows, j] * 32 + t.randint(32, (960,), device=D)
        light = t.randint(128, (960,), device=D) * 2
        target = mid[rows, j] + lights[light // 32]
        x = t.cat([base, lut[b], lut[light]], 1).view(10, 96, 32)
        h = layers[1](layers[0](x, q), q)
        err = layers[2](h, q, True).view(960, -1) - target
        if exclude is not None:
            err = err * keep
        loss = ((err.square() + 0.025 * err.abs()) * weight).mean()
        if shared:
            # A pose should still be recognizable with its coat-specific features muted.
            # Keep the residual small even if no supervised target exists for this key.
            residual = h[:, :, 32:98] - 0.5
            detail = t.bmm(residual, layers[2].w[:, :, 32:98].transpose(1, 2)).reshape(
                960, -1
            )
            shared_err = (err - detail) * keep
            loss = (
                loss
                + 0.25 * (shared_err.square() * weight).mean()
                + 0.04 * residual.square().mean()
                + 0.035 * (detail.square() * weight).mean()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        partition()
        if it % 500 == 0:
            print(it, float(err[:, ::4].detach().abs().mean()) * 255, flush=True)
    train.export(layers, path)


if __name__ == "__main__":
    fit(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
