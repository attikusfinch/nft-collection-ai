"""Train a pixel-only patch network. No per-pose weights or latent lookup."""

import sys
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import copy
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "focus"
sys.path.insert(1, str(BASE))
from face import (  # noqa: E402
    t,
    D,
    blocks,
    join,
    Layer,
    ste,
    write_layers,
    routing,
    roi,
    json,
    smooth,
    PREV,
    base,
)
from prepare import boxes  # noqa: E402

spec = spec_from_file_location("focus_restore", BASE / "restore.py")
restore = module_from_spec(spec)
spec.loader.exec_module(restore)
data = restore.data


class Shared(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = t.nn.ModuleList([Layer(1, 64, 64, True), Layer(1, 64, 64, True)])
        with t.no_grad():
            # Start with a local contrast filter, then learn nonlinear detail.
            eye = t.eye(64, device=D)
            near = (
                t.nn.functional.avg_pool2d(
                    eye.view(64, 1, 8, 8), 3, 1, 1, count_include_pad=False
                )
                .view(64, 64)
                .T
            )
            self.layers[0].w[0].copy_(2.5 * (eye - near))
            self.layers[0].b.fill_(0.5)
            self.layers[1].w[0].copy_(eye * 0.14)
            self.layers[1].b.fill_(128 / 255)

    def forward(self, x):
        q = blocks(x).mul(255).round().floor_divide(4) / 63
        v = self.layers[1](self.layers[0](q, 1), 1, True) - 128 / 255
        return ste((x + join(v)).clamp(0, 1), 1 / 255, 1)


def family(s):
    return "-".join(s.split("-")[:2]) if s.startswith("r") else str(s)


def dataset():
    cv2.setNumThreads(1)
    raw, labels, names = base.pool()
    meta = json.loads((PREV / "references.json").read_text())
    refs = np.array(meta["ids"]).flatten()
    fam = np.array([family(s) for s in names])
    held = np.isin(labels // 3, [3, 6, 11, 14, 17])
    test = np.isin(fam, fam[held])
    # No other crop of a Portrait reference participates in the synthetic pairs.
    cand = ~np.isin(fam, fam[refs])
    keys, ix = np.unique(fam[cand], return_index=True)
    ids = np.flatnonzero(cand)[ix]
    with ThreadPoolExecutor(8) as pool:
        b = np.concatenate(
            list(pool.map(boxes, np.array_split(raw[ids].byte().cpu().numpy(), 16)))
        )
    x, y, w, h = t.tensor(b, device=D).T
    cx = t.where(w > 0, x + w // 2, 64)
    cy = t.where(h > 0, y + h * 46 // 100, 60)
    d = t.arange(64, device=D)
    a = raw[ids]
    crops = (
        a[
            t.arange(len(a), device=D)[:, None, None],
            (cy - 32).clamp(0, 64)[:, None, None] + d[:, None],
            (cx - 32).clamp(0, 64)[:, None, None] + d,
        ]
        / 255
    )
    flags = test[ids]
    faces = b[:, 2] > 0
    fit = ~test[refs]
    assert set(fam[refs[fit]]).isdisjoint(fam[refs[~fit]])
    assert set(fam[ids]).isdisjoint(fam[refs])
    info = dict(
        train_synthetic=len(ids[~flags]),
        train_detected=int((faces & ~flags).sum()),
        test_synthetic_faces=int((flags & faces).sum()),
        train_real=int(fit.sum()),
        test_real=int((~fit).sum()),
        train_ids=ids[~flags].tolist(),
        test_ids=ids[flags & faces].tolist(),
        test_slots=np.flatnonzero(~fit).tolist(),
    )
    print({k: v for k, v in info.items() if isinstance(v, int)}, flush=True)
    (ROOT / "split.json").write_text(json.dumps(info))
    return (
        t.cat([crops[~flags], crops[~flags & faces]]),
        crops[flags & faces],
        t.tensor(fit, device=D),
    )


def blur(x):
    r = t.rand(len(x), 1, 1, device=D)
    a = x + (smooth(x, 3) - x) * (0.5 + 0.50 * r)
    a = a + (smooth(a, 3) - a) * t.rand_like(r) * 0.68
    return (
        (a + t.randn_like(a) * (0.003 + 0.016 * t.rand_like(r))).clamp(0, 1) * 255
    ).round() / 255


def metrics(x, y):
    a = x - smooth(x, 5)
    b = y - smooth(y, 5)
    return dict(
        mae=float((x - y).abs().mean() * 255),
        fine=float((a - b).abs().mean() * 255),
        contrast=float(a.abs().mean() * 255),
        similarity=float(
            t.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean()
        ),
    )


def train():
    t.manual_seed(1357)
    t.backends.cuda.matmul.allow_tf32 = True
    syn, held, fit = dataset()
    ref, outputs = data()
    where = roi(routing())
    raw = t.stack([x[where] for x in outputs])
    target = ref[where]
    real = raw[:, fit]
    lab = target[fit]
    net = Shared()
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = t.optim.Adam(net.parameters(), lr=0.0018, betas=(0.8, 0.98), fused=True)
    d = t.arange(48, device=D)
    for it in range(5200):
        n = 96
        ii = t.randint(len(syn), (n,), device=D)
        u, v = t.randint(17, (2, n, 1, 1), device=D)
        high = syn[ii[:, None, None], u + d[:, None], v + d]
        low = blur(high)
        if it >= 3000:
            j = t.randint(len(lab), (64,), device=D)
            x = real[t.randint(len(real), (64,), device=D), j]
            low = t.cat([low, x])
            high = t.cat([high, lab[j]])
        if it % 2:
            low, high = low.flip(2), high.flip(2)
        if it % 4 >= 2:
            low, high = low.flip(1), high.flip(1)
        z = net(low)
        diff = z - high
        loss = (
            diff.abs().mean()
            + 0.7 * (diff - smooth(diff, 5)).abs().mean()
            + 0.5 * smooth(z - low, 5).abs().mean()
        )
        loss += 0.18 * (diff.diff(dim=1).abs().mean() + diff.diff(dim=2).abs().mean())
        opt.param_groups[0]["lr"] = 0.0016 * (1 - 0.94 * it / 5200)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.04)
            if (it + 1) % 1000 == 0 or it == 5199:
                print(it + 1, float(loss), flush=True)
            if it in (2999, 5199):
                fn = "synthetic.bin" if it == 2999 else "shared.bin"
                with (ROOT / fn).open("wb") as f:
                    write_layers(f, ema)


if __name__ == "__main__":
    train()
