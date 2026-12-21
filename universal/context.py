"""Offline ceiling test: shared convolutional restoration with a 21x21 receptive field."""

import copy
from fit_shared import t, D, ROOT, data, roi, routing, smooth, dataset, blur
from torch import nn


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.SiLU(),
            *[
                nn.Sequential(nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.SiLU())
                for d in [1, 2, 3, 1, 1]
            ],
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, x):
        return (x + 0.12 * self.layers((x[:, None] - 0.5) * 3)[:, 0]).clamp(0, 1)


def train():
    t.manual_seed(23451)
    t.backends.cudnn.allow_tf32 = True
    syn, _, fit = dataset()
    target, outputs = data()
    loc = roi(routing())
    raw = t.stack([x[loc] for x in outputs])
    real = raw[:, fit]
    lab = target[loc][fit]
    net = Context().to(D, memory_format=t.channels_last)
    avg = copy.deepcopy(net).requires_grad_(False)
    opt = t.optim.AdamW(net.parameters(), lr=0.0014, fused=True)
    d = t.arange(48, device=D)
    for it in range(2400):
        n = 32 if it < 600 else 8
        u, v = t.randint(17, (2, n, 1, 1), device=D)
        high = syn[t.randint(len(syn), (n, 1, 1), device=D), u + d[:, None], v + d]
        low = blur(high)
        j = t.randint(len(lab), (48 - n,), device=D)
        raw_in = real[t.randint(len(real), (48 - n,), device=D), j]
        low = t.cat([low, raw_in])
        high = t.cat([high, lab[j]])
        if it % 2:
            low, high = low.flip(2), high.flip(2)
        if it % 4 >= 2:
            low, high = low.flip(1), high.flip(1)
        if it % 8 >= 4:
            low, high = low.transpose(1, 2), high.transpose(1, 2)
        with t.autocast("cuda", dtype=t.bfloat16):
            z = net(low)
        e = z - high
        loss = (
            e.abs().mean()
            + 0.8 * (e - smooth(e, 5)).abs().mean()
            + 0.42 * smooth(z - low, 7).abs().mean()
            + 0.5 * e.square().mean()
        )
        opt.param_groups[0]["lr"] = 0.0015 * (1 - 0.94 * it / 2400)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.03)
            if (it + 1) % 600 == 0:
                print(it + 1, float(loss), flush=True)
                t.save(avg.state_dict(), ROOT / "context.pt")


if __name__ == "__main__":
    train()
