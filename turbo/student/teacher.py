"""Batched Prism reference for distillation using the shipped integer weights.

Each call contains all training and held-out seeds for a single condition.
No original training corpus, external encoder or classifier is required.
"""
from pathlib import Path
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
LAYERS = ((64, 128, 1), (128, 128, 1), (128, 128, 4), (256, 1024, 4),
          (256, 128, 4), (128, 64, 4), (64, 64, 4))


def load_bank(name, device):
    folder = ROOT/"prism"/name
    buf = (folder/"model.bin").read_bytes() + (folder/"restore.bin").read_bytes()
    offset = 2272

    def read(dt, shape):
        nonlocal offset
        a = np.frombuffer(buf, dt, int(np.prod(shape)), offset).reshape(shape)
        offset += a.nbytes
        return a

    def layer(d, n, groups=1):
        # Dot products of up to 256 six-bit inputs and signed small integer
        # weights are exact in FP32. All rescaling is done in signed int64.
        w = read("i1", (groups, n, d))
        s = read("<u4", (groups, n))
        b = read("<i8", (groups, n))
        return (torch.tensor(w, device=device, dtype=torch.float32).transpose(1, 2),
                torch.tensor(s.astype("i8"), device=device),
                torch.tensor(b, device=device))

    modes = [[layer(*shape) for shape in LAYERS] for _ in range(2)]
    assert offset == 2781408
    head = [layer(80, 64), layer(64, 64)]
    roi = read("u1", (480, 577))
    assert offset == len(buf)
    header = np.frombuffer(buf, "u1", 2272)
    return modes, head, roi, header


def dense(x, layer, g=0, limit=63, original=None):
    w, s, b = layer
    y = ((x @ w[g]).to(torch.int64)*s[g] + b[g]) >> 18
    if original is not None:
        y += original.long()-128
    return y.clamp_(0, limit).float()


class Prism:
    def __init__(self, device="cuda"):
        self.device = device
        self.banks = [load_bank(k, device) for k in "ab"]
        self.stencils = {}
        for n in (4, 8, 16):
            edge = (lambda i: max(i-1, 0)) if n == 8 else (lambda i: min(i+1, n-1))
            idx = [(edge(y) if p & 2 else y)*n+(edge(x) if p & 1 else x)
                   for y in range(n) for x in range(n) for p in range(4)]
            self.stencils[n] = torch.tensor(idx, device=device)

    @torch.inference_mode()
    def render(self, ids):
        theme = int(ids[0, 0])
        slot = int(ids[0, 1]) >> 15
        assert np.all(ids[:, 0] == theme) and np.all((ids[:, 1] >> 15) == slot)
        ordinal = theme - 3*(theme >= 18)
        bank, mode, group = slot & 1, slot >> 3, ordinal//15
        modes, head, roi, h = self.banks[bank]
        layers = modes[mode]
        n = len(ids)
        seed = ids[:, 1].astype("i8") & 65535
        z = np.empty((n, 64), "u1")
        for i in range(32):
            seed = (seed*1664525+1013904223) & 0xffffffff
            z[:, i] = h[seed >> 24]
        z[:, 0] = 63*((slot >> 1) & 1)
        z[:, 1] = 63*((slot >> 2) & 1)
        z[:, 32:] = h[256+32*theme:288+32*theme]
        x = torch.tensor(z, device=self.device, dtype=torch.float32)
        context = dense(dense(x, layers[0]), layers[1])
        embedding = torch.cat([context, dense(context, layers[2], group)], -1)
        x = dense(embedding, layers[3], group).view(n, 16, 64)
        for j, side in enumerate((4, 8, 16)):
            window = x.index_select(1, self.stencils[side]).view(n, side*side, -1)
            x = dense(window, layers[4+j], group, 255 if side == 16 else 63)
            if side == 8:
                x = x.view(n, 64, 4, 16).flip(2)
            s = 8 if side == 16 else 2
            x = x.reshape(n, side, side, s, s, -1).transpose(2, 3).reshape(n, (s*side)**2, -1)
        y = x.view(n, 128, 128)
        entry = roi[8*ordinal + 2*((slot >> 1) & 3) + mode]
        top, left = 8*(int(entry[0]) >> 4), 8*(int(entry[0]) & 15)
        crop = y[:, top:top+48, left:left+48]
        raw = crop.reshape(n, 6, 8, 6, 8).transpose(2, 3).reshape(n, 36, 64)
        codes = torch.tensor(entry[1:], device=self.device, dtype=torch.float32).view(1, 36, 16)
        features = torch.cat((raw//4, codes.expand(n, -1, -1)), dim=-1)
        result = dense(dense(features, head[0]), head[1], limit=255, original=raw)
        crop.copy_(result.view(n, 6, 6, 8, 8).transpose(2, 3).reshape(n, 48, 48))
        return y.byte().cpu().numpy()
