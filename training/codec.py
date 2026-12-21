"""Train an ordered product codebook for 4x4 luminance tiles."""

from dataset import *
from torch import nn
import math


def tiles(x):
    return x.reshape(-1, 32, 4, 32, 4).transpose(2, 3).reshape(-1, 1024, 16)


def images(z):
    return z.reshape(-1, 32, 32, 4, 4).transpose(2, 3).reshape(-1, 128, 128)


def basis():
    g = t.arange(4, device=D).float()
    v, u = t.meshgrid(g, g, indexing="ij")
    a = t.stack([t.ones_like(u), u - 1.5, v - 1.5, (u - 1.5) * (v - 1.5)]).flatten(1)
    return F.normalize(a) * 4


levels = t.tensor([31, 7, 7, 7], device=D)


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("b", basis())
        self.enc = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 4))
        self.dec = nn.Sequential(
            nn.Linear(4, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 16)
        )
        for l in [self.enc[-1], self.dec[-1]]:
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)
        self.register_buffer("scale", t.tensor([1, 0.39, 0.39, 0.26], device=D))

    def encode(self, x):
        return (0.5 + (x @ self.b.T / 16 / self.scale + self.enc(x)) * 0.5).clamp(0, 1)

    def decode(self, z):
        h = z * 2 - 1
        return ((h * self.scale) @ self.b + self.dec(h)).clamp(-1, 1)

    def book(self):
        q = t.arange(16384, device=D)
        grid = t.stack([q >> 9, (q >> 6) & 7, (q >> 3) & 7, q & 7], 1)
        return ((self.decode(grid / levels) + 1) * 127.5).round().byte()


def fit():
    x, _, _ = pool()
    patches = tiles(x / 127.5 - 1).reshape(-1, 16)
    codec = Codec().to(D)
    opt = t.optim.AdamW(codec.parameters(), lr=0.002, fused=True)
    for i in range(3200):
        a = patches[t.randint(len(patches), (4096,), device=D)]
        z = codec.encode(a)
        q = (z * levels).round() / levels
        h = z + (q - z).detach()
        out = codec.decode(h)
        loss = (
            (out - a).square().mean()
            + 0.05 * (out - a).abs().mean()
            + 0.008 * (q.detach() - z).square().mean()
        )
        opt.param_groups[0]["lr"] = (
            0.001 * (1 + math.cos(math.pi * i / 3200)) + 0.000025
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(i, float((out - a).abs().mean().detach()) * 127.5, flush=True)
    t.save(codec.state_dict(), "codec.pt")
    codec.book().cpu().numpy().tofile("book.bin")


if __name__ == "__main__":
    fit()
