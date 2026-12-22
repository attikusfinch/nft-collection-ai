"""Learn TVM decoder filters on every training frame. The encoder stays offline."""

import time
import numpy as np
from prepare import D, Generator, ROOT, OLD, OUTPUT, t, json, training_pool
from planner import ste
from torch import nn


class Auto(Generator):
    def __init__(self):
        super().__init__()
        self.load_state_dict(
            t.load(OLD.parent / "layout/pose1200.pt", weights_only=True)
        )
        self.layers[:4].requires_grad_(False)
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(16, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 1),
        ).to(D)

    def plan(self, z, c):
        b = len(z) // 4
        x = self.encoder(z[:, None] - 0.5).reshape(4, b, 4, 64, 4, 4)
        x = t.stack([x[i, :, i] for i in range(4)]).flatten(0, 1).permute(0, 2, 3, 1)
        return ste((0.5 + x).clamp(0, 1), 1 / 63, 1)


def groups(ids):
    return [
        t.tensor(np.flatnonzero((ids - 3 * (ids >= 18)) // 15 == k), device=D)
        for k in range(4)
    ]


@t.no_grad()
def validate(net):
    with np.load(OUTPUT / "held.npz") as f:
        assert f["held"].all()
        x = t.tensor(f["x"], device=D) / 255
        idx = groups(f["ids"])
    error = []
    for i in range(0, max(map(len, idx)), 24):
        y = t.cat([x[a[t.arange(i, i + 24, device=D) % len(a)]] for a in idx])
        res = (net(y, None) - y).abs().mean((1, 2)).reshape(4, -1) * 255
        error.extend(res[k, : max(len(a) - i, 0)] for k, a in enumerate(idx))
    e = t.cat(error)
    assert len(e) == len(x)
    return dict(n=len(e), reconstruction_mae=float(e.mean()))


def run(steps=4200):
    t.manual_seed(5832)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    net = Auto()
    x, ids, _ = training_pool()
    x /= 255
    idx = groups(ids)
    seen = t.zeros(len(ids), device=D, dtype=t.bool)
    opt = t.optim.AdamW(
        [
            dict(params=net.encoder.parameters(), rate=0.0018),
            dict(params=net.layers[4:].parameters(), rate=0.00065),
        ],
        fused=True,
    )
    start = time.time()
    schedule = t.stack(
        [
            t.cat(
                [
                    a[t.randperm(len(a), device=D)]
                    for _ in range(steps * 20 // len(a) + 1)
                ]
            )[: steps * 20]
            for a in idx
        ]
    ).view(4, steps, 20)
    for step in range(steps):
        row = schedule[:, step].flatten()
        seen[row] = True
        y = x[row]
        if step % 2:
            y = y.flip(2)
        err = net(y, None) - y
        loss = (
            err.abs().mean()
            + err.square().mean()
            + 0.25 * (err.diff(dim=1).abs().mean() + err.diff(dim=2).abs().mean())
        )
        for g in opt.param_groups:
            g["lr"] = g["rate"] * (1 - 0.94 * step / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 500 == 499 or not step or step + 1 == steps:
            print(
                step + 1,
                round(time.time() - start, 1),
                float(err.detach().abs().mean() * 255),
                int(seen.sum()),
                flush=True,
            )
    assert seen.all()
    t.save(net.layers[4:].state_dict(), ROOT / "decoder.pt")
    t.save(net.encoder.state_dict(), ROOT / "encoder.pt")
    report = dict(train=int(seen.sum()), steps=steps, **validate(net))
    print(report)
    (ROOT / "warm.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
