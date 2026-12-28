"""Layers that TVM can execute exactly, in float for fast training or in integers.

All activations live in 0..63. A row computes floor(sum(w*x) + b) clamped to
the activation range. Channels talk to neighbours only through shifts.
"""
import torch
from torch import nn
from torch.nn import functional as F


def ste(x, y):
    return x + (y - x).detach()


def shifted(x, div, repeat=False):
    n = x.shape[1] // div if div else 0
    if not n:
        return x
    # Outside the grid a channel reads zero, or in the decoder its own edge site.
    p = F.pad(x[:, :4*n], (1, 1, 1, 1), mode="replicate") if repeat else F.pad(x[:, :4*n], (1, 1, 1, 1))
    return torch.cat((p[:, :n, 1:-1, :-2], p[:, n:2*n, 1:-1, 2:],
                      p[:, 2*n:3*n, :-2, 1:-1], p[:, 3*n:4*n, 2:, 1:-1], x[:, 4*n:]), 1)


class Row(nn.Module):
    """1x1 mixing after a free channel shift. Biases may depend on site and token."""

    def __init__(self, d, rows, shift=0, side=0, tokens=0, levels=63, gain=11., mid=20., steps=0):
        super().__init__()
        self.shift, self.levels, self.repeat = shift, levels, False
        self.gain, self.mid = gain, mid
        self.w = nn.Parameter(torch.randn(rows, d) / d**.5)
        self.b = nn.Parameter(torch.zeros(1, rows, side or 1, side or 1))
        self.words = nn.Parameter(torch.randn(tokens, rows, side or 1, side or 1)) if tokens else None
        self.time = nn.Parameter(torch.zeros(steps, rows, 1, 1)) if steps else None
        self.register_buffer("ready", torch.tensor(False))
        self.register_buffer("mask", torch.ones(rows, d))

    def raw(self, x, ids=None, t=None):
        v = F.conv2d(shifted(x, self.shift, self.repeat), (self.w * self.mask)[:, :, None, None]) + self.b
        if self.words is not None:
            v = v + self.words[ids].sum(1)
        if self.time is not None:
            v = v + self.time[t]
        return v

    @torch.no_grad()
    def calibrate(self, x, ids):
        """Data dependent start in place of batch normalization."""
        v = F.conv2d(shifted(x, self.shift, self.repeat), self.w[:, :, None, None])
        s = self.gain / v.std((0, 2, 3)).clamp(min=1e-4)
        self.w.mul_(s[:, None])
        self.b.copy_((self.mid - v.mean((0, 2, 3)) * s)[None, :, None, None].expand_as(self.b))
        if self.words is not None:
            self.words.mul_(self.gain * .35)
        self.ready.fill_(True)

    def forward(self, x, ids=None, t=None):
        if not self.ready:
            self.calibrate(x, ids)
        v = self.raw(x, ids, t)
        v = ste(v, v.floor())
        y = v.clamp(0, self.levels)
        if self.levels == 255:
            y = y + .04*((v - y) - (v - y).detach())
        return y


def coupled(x):
    """28 filters: sixteen luminance details and four 2x2 colours per channel."""
    return F.pixel_shuffle(x[:, :16], 4) + F.interpolate(F.pixel_shuffle(x[:, 16:], 2), scale_factor=2)


class Decoder(nn.Module):
    """8x8 latent to 128x128 RGB. It never sees the request.

    With `fine` the c channels are a 16x16 latent of c/4 channels, folded 2x2.
    """

    def __init__(self, c, a=44, b=24, shift=8, place=True, pre=0, mid=0, flat=0, repeat=0, fine=0):
        super().__init__()
        self.fine = bool(fine)
        if fine: c, place = c//4, False
        # Optional extra layers look further around before drawing.
        self.pre = Row(c, pre, shift, 8*(place and flat < 2)) if pre else None
        self.mid = Row(a, a, shift, 16*(place and not flat)) if mid else None
        place = place and flat < 2
        c = pre or c
        # Biases may depend on the site. A literal costs the same either way.
        self.up1 = Row(c, a if fine else 4*a, shift, 8*place)
        self.up2 = Row(a, 4*b, shift, 16*place*(not flat))
        self.rgb = Row(b, 28, shift, gain=30., mid=64.)
        for r in (self.pre, self.mid, self.up1, self.up2, self.rgb):
            if r is not None: r.repeat = bool(repeat)

    @torch.no_grad()
    def widen(self, old):
        """Copy a narrower decoder. New channels start silent."""
        def place(small, big, div=8):
            n, m = small//div, big//div
            i = torch.arange(small)
            return torch.where(i < 4*n, (i // max(n, 1))*m + i % max(n, 1), i - 4*n + 4*m)
        a0, b0 = old["up2.w"].shape[1], old["rgb.w"].shape[1]
        ia, ib = place(a0, self.up2.w.shape[1]), place(b0, self.rgb.w.shape[1])
        grow = lambda i: (4*i[:, None] + torch.arange(4)).flatten()
        for r, n, i, j in ((self.up1, "up1", grow(ia), None), (self.up2, "up2", grow(ib), ia), (self.rgb, "rgb", torch.arange(28), ib)):
            w = r.w if j is None else r.w.new_zeros(r.w.shape)
            if j is None: w[i] = old[n+".w"]
            else:
                w[:] = r.w*.3*old[n+".w"].square().mean().sqrt()*r.w.shape[1]**.5
                w[i] = 0; w[i[:, None], j] = old[n+".w"]; r.w.copy_(w)
            if j is None: r.w[~torch.isin(torch.arange(len(r.w)), i).to(r.w.device)] *= .3*old[n+".w"].square().mean().sqrt()*r.w.shape[1]**.5
            r.b.fill_(20.); r.b[:, i] = old[n+".b"]; r.ready.fill_(True)

    def forward(self, z):
        if self.pre is not None:
            z = self.pre(z)
        x = self.up1(F.pixel_shuffle(z, 2)) if self.fine else F.pixel_shuffle(self.up1(z), 2)
        if self.mid is not None:
            x = self.mid(x)
        x = F.pixel_shuffle(self.up2(x), 2)
        if not self.rgb.ready:
            self.rgb.calibrate(x, None)
        v = coupled(self.rgb.raw(x))
        v = ste(v, v.floor())
        y = v.clamp(0, 255)
        return y + .04*((v - y) - (v - y).detach())


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(16, d), nn.SiLU(), nn.Conv2d(d, d, 3, padding=1),
                               nn.GroupNorm(16, d), nn.SiLU(), nn.Conv2d(d, d, 3, padding=1))

    def forward(self, x):
        return x + self.f(x)


class Encoder(nn.Module):
    """Only used in training."""

    def __init__(self, c, width=64, fine=0):
        super().__init__()
        d = [width, width*2, width*3, width*4] + [width*4]*(not fine)
        m = [nn.Conv2d(3, d[0], 3, padding=1)]
        for i in range(len(d)-1):
            m += [Block(d[i]), nn.Conv2d(d[i], d[i+1], 4, 2, 1)]
        self.fine = bool(fine)
        if fine: c = c//4
        self.register_buffer("mu", torch.zeros(1, c, 1, 1)); self.register_buffer("sd", torch.ones(1, c, 1, 1))
        self.c = c
        self.net = nn.Sequential(*m, Block(d[-1]), Block(d[-1]), nn.GroupNorm(16, d[-1]), nn.SiLU(),
                                 nn.Conv2d(d[-1], c, 1))

    def forward(self, x):
        return self.fold((self.net(x).float() - self.mu)/self.sd)

    def fold(self, z):
        return F.pixel_unshuffle(z, 2) if self.fine else z

    def unit(self, x):
        """Training pass with every channel held at deviation .84."""
        z = self.net(x).float()
        mu, sd = z.mean((0, 2, 3), keepdim=True), z.std((0, 2, 3), keepdim=True)/.84
        with torch.no_grad():
            self.mu.lerp_(mu, .02); self.sd.lerp_(sd, .02)
        return self.fold((z - ste(mu, self.mu))/ste(sd, self.sd))


SIZES = (16, 12, 8, 5, 8, 2)
OFFSETS = tuple(sum(SIZES[:i]) for i in range(6))


class Denoiser(nn.Module):
    """One set of weights for every step. Predicts the clean latent."""

    def __init__(self, c, h1=96, h2=96, u=24, v=24, steps=4, shift=8):
        super().__init__()
        self.u = u
        w = sum(SIZES)
        self.l1 = Row(c, h1, shift, 8, w, steps=steps)
        self.mid = Row(4*u, 4*v, shift, 4, w, steps=steps)
        self.l2 = Row(h1 + v, h2, shift, 8, steps=steps)
        self.l3 = Row(h2 + c, c, shift, 8, steps=steps, mid=32.)
        # How much of the noisy input survives, separately for each step.
        self.skip = nn.Parameter(torch.full((steps, c, 1, 1), .5))
        self.register_buffer("offsets", torch.tensor(OFFSETS), persistent=False)

    def forward(self, x, t, y):
        """x: 0..63 integers. t: step index per example."""
        ids = y + self.offsets
        h1 = self.l1(x, ids, t)
        m = F.pixel_shuffle(self.mid(F.pixel_unshuffle(h1[:, :self.u], 2), ids, t), 2)
        h2 = self.l2(torch.cat((h1, m), 1), None, t)
        z = torch.cat((h2, x), 1)
        if not self.l3.ready:
            self.l3.calibrate(z, None)
        v = self.l3.raw(z, None, t) + self.keep()[t]*(x - 32)
        return ste(v, v.floor()).clamp(0, 63)

    def keep(self):
        return self.skip


class Bank(nn.Module):
    """A Row whose matrix is picked by the step and by one trait (mixture of experts).

    A picture still pays for one matrix per layer and step. Only storage grows.
    """

    def __init__(self, d, rows, side, steps, route=None, words=True, mid=20., shift=8):
        super().__init__()
        self.route, self.shift, self.mid = route, shift, mid
        n = steps*(SIZES[route] if route is not None else 1)
        self.shared = nn.Parameter(torch.randn(rows, d)/d**.5)
        self.w = nn.Parameter(torch.zeros(n, rows, d))
        self.b = nn.Parameter(torch.zeros(steps, rows, side, side))
        self.words = nn.Parameter(torch.randn(sum(SIZES), rows, side, side)*.35) if words else None
        self.register_buffer("mask", torch.ones(n, rows, d))
        self.register_buffer("ready", torch.tensor(False))

    def matrix(self):
        return (self.shared + self.w)*self.mask

    def raw(self, x, ids, t, y):
        k = t if self.route is None else t*SIZES[self.route] + y[:, self.route]
        n, d, h, w = x.shape
        v = torch.bmm(self.matrix()[k], shifted(x, self.shift).flatten(2)).view(n, -1, h, w) + self.b[t]
        if self.words is not None:
            v = v + self.words[ids].sum(1)
        return v

    def forward(self, x, ids, t, y, extra=0):
        if not self.ready:
            with torch.no_grad():
                v = F.conv2d(shifted(x, self.shift), self.shared[:, :, None, None])
                s = 11/v.std((0, 2, 3)).clamp(min=1e-4)
                self.shared.mul_(s[:, None])
                self.b.copy_((self.mid - v.mean((0, 2, 3))*s)[None, :, None, None].expand_as(self.b))
                if self.words is not None:
                    self.words.mul_(11)
                self.ready.fill_(True)
        v = self.raw(x, ids, t, y) + extra
        return ste(v, v.floor()).clamp(0, 63)


class Experts(nn.Module):
    """The denoiser. Style, view, headwear and world each steer one layer."""

    def __init__(self, c, h=160, u=40, steps=4, shift=8):
        super().__init__()
        self.u = u
        self.l1 = Bank(c, h, 8, steps, 5, shift=shift)
        self.mid = Bank(4*u, 4*u, 4, steps, 3, shift=shift)
        self.l2 = Bank(h + u, h, 8, steps, 1, shift=shift)
        self.l3 = Bank(h + c, c, 8, steps, 2, mid=32., shift=shift)
        self.skip = nn.Parameter(torch.full((steps, c, 1, 1), .5))
        self.register_buffer("offsets", torch.tensor(OFFSETS), persistent=False)

    def integer_skip(self, t):
        return self.skip[t]

    def forward(self, x, t, y):
        ids = y + self.offsets
        h1 = self.l1(x, ids, t, y)
        m = F.pixel_shuffle(self.mid(F.pixel_unshuffle(h1[:, :self.u], 2), ids, t, y), 2)
        h2 = self.l2(torch.cat((h1, m), 1), ids, t, y)
        return self.l3(torch.cat((h2, x), 1), ids, t, y, self.integer_skip(t)*(x - 32))


def blend(x0, eps, a):
    """Noisy latent with a of 64 parts data."""
    v = (a*x0 + (64 - a)*eps + 32)/64
    return ste(v, v.floor())


def ratios(levels):
    """Euler steps of the flow: next = (p*x + (64-p)*x0 + 32) >> 6."""
    p, a = [], 0.
    for b in levels[1:]:
        p.append(round(64*(64 - b)/(64 - a)))
        a = 64 - (64 - a)*p[-1]/64
    return p
