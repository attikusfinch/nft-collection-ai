"""A slot-free generator. Shared local kernels, with four output phases per site."""

from pathlib import Path
import sys
import torch as t
from torch import nn
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "training"))
import train as base  # noqa: E402
from train import D, Layer, ste, levels  # noqa: E402

# Two-by-two spatial neighborhoods, then depth-to-space.
SPEC = [(64, 128), (128, 128), (128, 1024), (256, 128), (128, 64), (64, 16)]
S = 1 << 18


def unfold(x):
    n, h, w, c = x.shape
    p = t.cat((x, x[:, -1:]), 1)
    p = t.cat((p, p[:, :, -1:]), 2)
    return t.cat(
        [p[:, i : i + h, j : j + w] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))], 3
    )


def shuffle(y):
    n, h, w, d = y.shape
    return (
        y.reshape(n, h, w, 2, 2, d // 4)
        .transpose(2, 3)
        .reshape(n, h * 2, w * 2, d // 4)
    )


def noise(n):
    return (t.randn(n, 32, device=D) / 6 + 0.5).clamp(0, 1)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Parameter(t.randn(21, 32, device=D) * 0.23)
        self.coat = nn.Parameter(t.randn(3, 32, device=D) * 0.12)
        self.layers = nn.ModuleList([Layer(1, d, h, True) for d, h in SPEC])
        with t.no_grad():
            for i, layer in enumerate(self.layers):
                layer.b.fill_(0.5)
                if i == 5:
                    layer.w.mul_(0.35)

    def cond(self, c):
        return (0.5 + self.scene[c // 3] + self.coat[c % 3]).clamp(0, 1)

    def forward(self, z, c, q=0):
        x = ste(t.cat([z, self.cond(c)], 1), 1 / 63, q)
        for i, layer in enumerate(self.layers):
            if i == 3:
                x = x.reshape(-1, 4, 4, 64)
            if i >= 3:
                # Alternating directions avoid starving the left and top edge of context.
                if i == 4:
                    x = x.flip((1, 2))
                x = shuffle(layer(unfold(x), q, i == 5))
                if i == 4:
                    x = x.flip((1, 2))
            else:
                x = layer(x, q)
        x = x.clamp(0, 1)
        return ste(x, 1 / levels, q)


def decode(z):
    code = (z * levels).round().long()
    idx = (code[..., 0] << 9) | (code[..., 1] << 6) | (code[..., 2] << 3) | code[..., 3]
    book = t.tensor(np.fromfile("book.bin", "u1").reshape(-1, 16), device=D)
    return base.images(book[idx].float())


def dataset():
    raw, ids, names = base.pool()
    order = np.array(json.loads(Path("prior.json").read_text())).reshape(60, 32)
    held = order[:, :16].ravel()[base.split().flatten().cpu().numpy() == 0]

    def family(n):
        return "-".join(n.split("-")[:2]) if n.startswith("r") else n

    reserved = {family(names[i]) for i in held}
    keep = np.array([i for i in order.ravel() if family(names[i]) not in reserved])
    assert not np.intersect1d(keep, held).size
    return (
        raw[keep] / 127.5 - 1,
        t.tensor(ids[keep], device=D, dtype=t.long),
        held,
        keep,
    )
