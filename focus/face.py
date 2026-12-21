"""Spatially routed integer residual network for the Portrait decoder."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "portrait"
sys.path.insert(1, str(HERE.parent / "detail"))
from network32 import t, D, base, json, F, Layer, ste  # noqa: E402,F401
from weights import lookup, Integer, Integer32  # noqa: E402,F401
from integer import write_layers  # noqa: E402,F401
from compare import predict  # noqa: E402,F401
from learn import smooth  # noqa: E402,F401

SIZE = 48
SIDE = 6
LANES = 16
PER = 1 + 36 * 16


def routing():
    data = json.loads((PREV / "references.json").read_text())
    boxes = t.tensor(data["boxes"], device=D).view(-1, 4)
    x, y, w, h = boxes.T
    # Align to complete output tiles. For profiles and sleeping kittens, center the crop.
    x = t.where(w > 0, x + w // 2, 64)
    y = t.where(h > 0, y + (h * 46) // 100, 60)
    return ((y + 4) // 8 - 3).clamp(0, 10) * 16 + ((x + 4) // 8 - 3).clamp(0, 10)


def indices(ids):
    theme, seed = t.tensor(ids, device=D).T
    return (theme - 3 * (theme >= 18)) * 8 + 2 * ((seed >> 16) & 3) + (seed >> 18)


def roi(pos):
    d = t.arange(SIZE, device=D)
    return (
        t.arange(len(pos), device=D)[:, None, None],
        ((pos >> 4) * 8)[:, None, None] + d[:, None],
        ((pos & 15) * 8)[:, None, None] + d,
    )


def blocks(x):
    return x.reshape(-1, 6, 8, 6, 8).transpose(2, 3).reshape(-1, 36, 64)


def join(x):
    return x.reshape(-1, 6, 6, 8, 8).transpose(2, 3).reshape(-1, 48, 48)


class Face(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.codes = t.nn.Parameter(t.full((480, 36, 16), 0.5, device=D))
        self.layers = t.nn.ModuleList([Layer(1, 80, 64, True), Layer(1, 64, 64, True)])
        with t.no_grad():
            self.layers[0].b.fill_(0.5)
            self.layers[1].b.fill_(128 / 255)
            self.layers[1].w.mul_(0.11)

    def forward(self, x, idx, drop=False):
        view = blocks(x)
        codes = ste(self.codes[idx].clamp(0, 1), 1 / 63, 1)
        if drop:
            codes = t.where(t.rand(len(x), 1, 1, device=D) < 0.09, 32 / 63, codes)
        y = t.cat([(view * 255).round().floor_divide(4) / 63, codes], dim=-1)
        hidden = self.layers[0](y, 1)
        delta = self.layers[1](hidden, 1, True) - 128 / 255
        return ste(join(view + delta).clamp(0, 1), 1 / 255, 1)


class Focus(Integer):
    def __init__(self, path, both_styles=True, ablate=False):
        super().__init__(path, both_styles=both_styles)
        import numpy as np

        with (path.parent / "restore.bin").open("rb") as f:

            def read(n, dt):
                a = np.fromfile(f, dt, n)
                assert len(a) == n
                return t.tensor(a.astype("int64"), device=D)

            self.head = []
            for n in (80, 64):
                self.head.append(
                    (
                        read(n * 64, "i1").view(64, n).float(),
                        read(64, "<u4"),
                        read(64, "<i8"),
                    )
                )
            route = read(PER * 480, "u1").view(480, PER)
            assert not f.read(1)
        self.pos = route[:, 0]
        self.codes = route[:, 1:].view(480, 36, 16)
        if ablate:
            self.codes.fill_(32)

    def __call__(self, ids):
        x = super().codes(ids)
        k = indices(ids)
        box = roi(self.pos[k])
        orig = blocks(x[box])
        h = t.cat([(orig.long() >> 2), self.codes[k]], 2)
        for i, (w, m, b) in enumerate(self.head):
            h = ((h.float() @ w.T).long() * m + b) >> 18
            if i == 0:
                h = h.clamp(0, 63)
        x[box] = join((orig + h - 128).clamp(0, 255))
        return x
