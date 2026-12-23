"""A small factorized conditional generator with a TVM-friendly integer path.

No per-example latents, Cartesian product embeddings, reference images or
image patches are parameters. Every output pixel passes through the same
network. BN is folded only for calibrated evaluation and fine tuning.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

FACTORS = (4, 8, 8)
WITH_VIEWS = (*FACTORS, 5)
WITH_EXTRA = (*WITH_VIEWS, 4, 3)


def dimensions(views=False, extra=False, view_codes=1):
    assert view_codes in (1, 4)
    if view_codes > 1:
        assert views and extra
        return (*FACTORS, 5 * view_codes, 4, 3)
    if extra:
        assert views
        return WITH_EXTRA
    return WITH_VIEWS if views else FACTORS


def offsets(views=False, extra=False, view_codes=1):
    groups = dimensions(views, extra, view_codes)
    return torch.tensor([sum(groups[:i]) for i in range(len(groups))])


def conditioned(y, z, codes, zero=0):
    """Refine a view using the first two latent signs. Keep public tags intact."""
    if codes == 1:
        return y
    assert codes == 4 and y.shape == (len(z), 6) and z.shape[1] >= 2
    bits = (z[:, 0] >= zero).long() + 2 * (z[:, 1] >= zero).long()
    labels = y.clone()
    labels[:, 3] = codes * y[:, 3] + bits
    return labels


LEVELS = 63
CLIP = 4.0
NOISE_SCALE = 12
NOISE_ZERO = 32


@dataclass(frozen=True)
class Shape:
    z: int = 24
    channels: tuple = (112, 64, 40, 24)
    # Optionally inject separate spatial features at the first upsample.
    second: bool = True
    shift: int = 8
    middle: int = 0
    low: int = 4
    views: bool = False
    deep: bool = False
    extra: bool = False
    spectrum: tuple = ()
    wide: bool = False
    coupled: bool = False
    fine: bool = False
    fine_words: tuple = ()
    # One independent input attribute may route a hidden 1x1 convolution.
    # -1 means a common matrix. Output projections and grids stay shared.
    routes: tuple = ()
    # A folded 2x2 hidden plane has half as many boundary crossings.
    head_shift: int = 0
    view_codes: int = 1

    def __post_init__(self):
        if self.view_codes != 1:
            assert self.view_codes == 4 and self.extra and not self.routes and self.z >= 2
        if self.head_shift:
            assert self.spectrum and 4 < self.head_shift <= 16
        if self.spectrum:
            assert self.low==4 and len(self.channels)==4 and len(self.spectrum) in (2,3)
            if len(self.spectrum)==3:
                y,c,size=self.spectrum
                assert size==256 and y+2*c<=48
        assert not self.fine or self.wide or self.spectrum
        if self.routes:
            assert self.extra and self.views and len(self.routes) == len(self.channels)-1
            assert not self.middle and any(i >= 0 for i in self.routes)
            assert all(-1 <= i < len(WITH_EXTRA) for i in self.routes)
            for i, enabled in zip(self.routes, (self.second, self.deep, self.fine)):
                assert i == -1 or enabled
            if self.routes[-1] >= 0 and self.fine_words:
                assert self.routes[-1] in self.fine_words
        if self.fine_words:
            assert self.fine
            assert set(self.fine_words) <= set(range(len(dimensions(self.views,self.extra))))
        assert not self.coupled or self.wide
        if self.wide:
            assert self.low == 4 and len(self.channels) == 4 and not self.spectrum
        assert not self.extra or self.views
        assert self.low in (4, 8)
        assert all(n % 4 == 0 for n in self.channels)
        assert self.z <= 32 and 4 <= self.shift <= 16

    @property
    def size(self):
        if self.spectrum:
            return self.spectrum[2] if len(self.spectrum)==3 else 128
        return 128 if self.wide else self.low << len(self.channels)


def training_clamp(x, low, high, leak=0.):
    # Identical forward values. During optional late refinement a small
    # derivative beyond the clamp lets a clipped highlight recover.
    bounded = x.clamp(low,high)
    if not leak:
        return bounded
    excess = x-bounded
    return bounded+(excess-excess.detach())*leak


def noise_lut():
    q = (torch.arange(256, dtype=torch.float64) + 0.5) / 256
    p = torch.erfinv(q * 2 - 1) * math.sqrt(2)
    return (p * NOISE_SCALE + NOISE_ZERO).round().clamp(0, LEVELS).long()


def shifted(x, div):
    # The first four equal groups move one pixel, with zero padding.
    # Increasing div leaves more local channels unchanged.
    n = x.shape[1] // div
    if not n:
        return x
    assert n * 4 <= x.shape[1]
    p = F.pad(x[:, : 4 * n], (1, 1, 1, 1))
    return torch.cat((
        p[:, :n, 1:-1, :-2], p[:, n:2*n, 1:-1, 2:],
        p[:, 2*n:3*n, :-2, 1:-1], p[:, 3*n:4*n, 2:, 1:-1],
        x[:, 4*n:],
    ), 1)


class Factors(nn.Module):
    """Sum of independent learned word embeddings, each a feature grid."""
    def __init__(self, channels, size, std, views=False, extra=False, active=()):
        super().__init__()
        self.grid = nn.Parameter(torch.empty(sum(dimensions(views, extra)), channels, size, size))
        nn.init.normal_(self.grid, 0.0, std)
        self.register_buffer("offsets", offsets(views, extra), persistent=False)

        select = None
        if active:
            bits = [int(j in active) for j,n in enumerate(dimensions(views,extra)) for _ in range(n)]
            select = torch.tensor(bits).view(-1,1,1,1)
        self.register_buffer("active",select,persistent=False)

    def effective(self):
        return self.grid if self.active is None else self.grid*self.active

    def expand_views(self, codes):
        # Duplicate just one factor. All views start with the same logits
        # as the parent and diverge under the paired geometric objective.
        def expand(t):
            view = t[20:25].repeat_interleave(codes, dim=0)
            return torch.cat((t[:20], view, t[25:]))
        assert len(self.grid) == 32 and codes == 4
        self.grid = nn.Parameter(expand(self.grid.detach()))
        if self.active is not None:
            self.active = expand(self.active)
        self.offsets = offsets(True, True, codes).to(self.grid.device)

    def forward(self, y, grid=None):
        if grid is None:
            grid = self.effective()
        return grid[y + self.offsets].sum(1)


class Stem(nn.Module):
    def __init__(self, shape):
        super().__init__()
        n, s = shape.channels[0], shape.low
        self.s = s
        self.affine = nn.Linear(shape.z, s*s*n, bias=False)
        nn.init.normal_(self.affine.weight, 0, 0.5 / math.sqrt(shape.z))
        self.factors = Factors(n, s, 0.5, shape.views, shape.extra)
        self.bn = nn.BatchNorm2d(n)

    def forward(self, z, y):
        return self.bn(
            self.affine(z).reshape(len(y), -1, self.s, self.s) + self.factors(y)
        ).clamp(0, CLIP)


class Layer(nn.Module):
    def __init__(self, d, n, s, up=True, shift=0, inject=False, last=False, views=False, extra=False, wide=False, active=(), route=-1):
        super().__init__()
        self.d, self.n, self.size = d, n, s
        self.up, self.shift, self.last = up, shift, last
        assert not wide or (last and up and not inject)
        self.growth = 4 if wide else 2 if up else 1
        self.route = route
        assert route < 0 or (extra and inject and not last)
        self.branches = WITH_EXTRA[route] if route >= 0 else 1
        self.rows = n * self.growth**2
        self.mix = nn.Conv2d(d, self.branches * self.rows, 1, bias=last)
        nn.init.kaiming_normal_(self.mix.weight)
        if self.branches != 1:
            # Start with the same features. Updates then specialize by
            # attribute, with one gradient path per training example.
            with torch.no_grad():
                w = self.mix.weight.view(self.branches, self.rows, d)
                w[1:].copy_(w[0].clone())
        if last:
            with torch.no_grad():
                self.mix.weight.mul_(0.34)
                self.mix.bias.zero_()
        self.factors = Factors(n, s * (2 if up else 1), 0.27, views, extra, active) if inject else None
        self.bn = None if last else nn.BatchNorm2d(n)

    def forward(self, x, y):
        x = shifted(x, self.shift) if self.shift else x
        if self.branches > 1:
            w = self.mix.weight.view(self.branches, self.rows, self.d)
            rows = w.index_select(0, y[:, self.route])
            x = torch.bmm(x.flatten(2).transpose(1, 2), rows.transpose(1, 2))
            x = x.transpose(1, 2).reshape(-1, self.rows, self.size, self.size)
        else:
            x = self.mix(x)
        if self.up:
            x = F.pixel_shuffle(x, self.growth)
        if self.factors:
            x = x + self.factors(y)
        if self.last:
            return x.clamp(-1, 1)
        return self.bn(x).clamp(0, CLIP)


class Generator(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape = shape
        self.stem = Stem(shape)
        layers = []
        d = shape.channels[0]
        s = shape.low
        if shape.middle:
            layers.append(Layer(d, shape.middle, s, up=False))
            d = shape.middle
        for i, n in enumerate((*shape.channels[1:], 3)):
            last = n == 3
            if shape.coupled and last:
                from coupled import Coupled
                layers.append(Coupled(d, s, shape.shift))
                break
            if shape.spectrum and last:
                from spectral import Spectral
                layers.append(Spectral(d,s,shape.head_shift or shape.shift,shape.spectrum))
                break
            up = not shape.spectrum or shape.size==256 or i<2
            layers.append(Layer(d, n, s, up=up, shift=shape.shift if i else 0,
                                inject=(shape.second and not i) or (shape.deep and i == 1) or (shape.fine and i == 2),
                                last=last, views=shape.views, extra=shape.extra, wide=shape.wide and last,
                                active=shape.fine_words if i==2 else (),
                                route=shape.routes[i] if shape.routes and not last else -1))
            if up:
                s *= layers[-1].growth
            d = n
        self.layers = nn.ModuleList(layers)
        if shape.view_codes > 1:
            for layer in (self.stem, *self.layers):
                if layer.factors:
                    layer.factors.expand_views(shape.view_codes)

    def forward(self, z, y):
        y = conditioned(y, z, self.shape.view_codes)
        x = self.stem(z, y)
        for layer in self.layers:
            x = layer(x, y)
        return x

    def cost(self):
        s = self.shape
        stem = self.stem.affine.weight.numel()
        macs = sum(l.mix.weight.numel() * l.size**2 // getattr(l,"branches",1) for l in self.layers)
        words = sum(l.mix.out_channels * l.size**2 // (16*getattr(l,"branches",1)) for l in self.layers)
        return dict(parameters=sum(p.numel() for p in self.parameters()),
                    macs=stem + macs, stem=stem, words=words + stem // (16*s.z),
                    pixels=s.size**2)


def load_generator(src, device="cpu"):
    p = torch.load(src, map_location=device, weights_only=True)
    g = Generator(Shape(**p["shape"])).to(device)
    g.load_state_dict(p["generator"])
    return g.eval(), p
