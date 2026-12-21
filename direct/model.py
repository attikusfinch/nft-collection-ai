"""Four scene-specialized spatial decoders with shared noise mapping."""

from pathlib import Path
import sys
import numpy as np
import torch as t
from torch import nn

ROOT = Path(__file__).resolve().parent
CONV = ROOT.parent / "conv"
sys.path.insert(0, str(CONV))
from network import (  # noqa: E402
    SPEC as OLD_SPEC,
    S,
    D,
    base,
    Layer,
    ste,
    levels,
    unfold,
    shuffle,
    dataset as prior_data,
)

SPEC = [*OLD_SPEC[:-1], (64, 64)]
BANKS = (1, 1, 4, 4, 4, 4)


def group(theme):
    return (theme - 3 * (theme >= 18)) // 15


def training_data():
    x, ids, names = base.pool()
    _, _, held, curated = prior_data()

    def family(n):
        return "-".join(n.split("-")[:2]) if n.startswith("r") else n

    reserved = {family(names[j]) for j in held}
    keep = np.array([j for j, name in enumerate(names) if family(name) not in reserved])
    assert not set(held) & set(keep)
    assert set(curated) <= set(keep)
    return (
        x[keep] / 127.5 - 1,
        t.tensor(ids[keep], device=D, dtype=t.long),
        np.isin(keep, curated),
        keep,
    )


class Generator(nn.Module):
    def __init__(self, teacher=False):
        self.teacher = teacher
        super().__init__()
        self.emb = nn.Parameter(t.zeros(63, 32, device=D))
        self.layers = nn.ModuleList(
            [
                Layer(g, d, h, True)
                for (d, h), g in zip(OLD_SPEC if teacher else SPEC, BANKS)
            ]
        )

    @t.no_grad()
    def bootstrap(self):
        # Recover real-valued weights from the previous public inference format.
        with (ROOT.parent / "experts" / "model.bin").open("rb") as f:

            def read(n, dt):
                return t.tensor(np.fromfile(f, dt, n).astype("float64"), device=D)

            f.seek(256)
            self.emb.copy_(read(63 * 32, "u1").view(63, 32) / 63)
            for i, (layer, (d, h)) in enumerate(zip(self.layers, OLD_SPEC)):
                if i == 5 and not self.teacher:
                    break
                g = BANKS[i]
                w = read(g * d * h, "i1").view(g, h, d)
                m = read(g * h, "<u4").view(g, h)
                b = read(g * h, "<i8").view(g, h)
                limit = levels.repeat(4) if i == 5 else 63
                scale = m * 63 / (S * limit)
                layer.w.copy_(w * scale[..., None])
                layer.b.copy_(
                    (b - S / 2 + ((w.sum(2) * m * 63 + 1) // 2)) / (S * limit)
                )
        return self

    def cond(self, c):
        return self.emb[c].clamp(0, 1)

    def forward(self, z, c, q=1, features=False):
        # Training supplies equal-sized batches for the four banks in bank order.
        n = len(c)
        x = ste(t.cat([z, self.cond(c)], 1), 1 / 63, q)
        for i, layer in enumerate(self.layers):
            if i == 3:
                x = x.reshape(n, 4, 4, 64)
            if i == 4:
                x = x.flip((1, 2))
            if i >= 3:
                x = unfold(x)
            if i == 5 and features:
                return x - 0.5
            if i >= 2:
                shape = x.shape[:-1]
                x = layer(x.reshape(4, -1, x.shape[-1]), q, i == 5).view(*shape, -1)
            else:
                x = layer(x, q)
            if i == 5 and not self.teacher:
                return ste(
                    x.view(n, 16, 16, 8, 8)
                    .transpose(2, 3)
                    .reshape(n, 128, 128)
                    .clamp(0, 1),
                    1 / 255,
                    q,
                )
            if i >= 3:
                x = shuffle(x)
            if i == 4:
                x = x.flip((1, 2))
        return ste(x.clamp(0, 1), 1 / levels, q)
