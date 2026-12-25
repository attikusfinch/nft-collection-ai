"""Train the whole generator in the integer arithmetic that TVM executes.

Earlier editions trained a float network and converted it. Here every
forward pass already rounds weights, word columns and activations, so the
exported file is the trained network, not an approximation of it.

SCF7 adds four hidden variants per coat (breed, pattern, eye colour). Signs of
latents 2 and 3 select one, just as latents 0 and 1 refine the view. This costs
table space but no extra arithmetic at mint.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as sn

from breeds_data import ROOT as DATA
from contours import contour_loss
from coupled import expand, groups as blocks
from detail import DetailCritic, lattice, local_edges
from eye_loss import centers, windows
from face_loss import PortraitCritic, portrait_pairs, proportions
from landmarks import load_locator
from network import shifted
from train import seams
from vision import Vision
from vocabulary import CACHE, HERE

GROUPS = (16, 12, 32, 20, 8, 10)
LABELS = (16, 12, 8, 5, 8, 2)
OFFSETS = tuple(sum(GROUPS[:i]) for i in range(6))
VALIDATION = 768
MARGIN = .02


def factored(w):
    """Least-squares split of 48 RGB filters into 16 details and 12 colors.

    The contract evaluates the 28 shared filters once, see coupled.cjs.
    """
    ids = blocks(w.device)
    cube = w.view(3, 16, *w.shape[1:])
    color = torch.stack([cube[:, ids == g].mean(1) for g in range(4)], 1)
    detail = cube.mean(0) - color.mean(0)[ids]
    return torch.cat((detail, color.flatten(0, 1)))


def ste(x, y):
    return x + (y - x).detach()


def rounded(x):
    return ste(x, x.round())


class Layer(nn.Module):
    """One packed layer. Parameters are in activation units, before 2**k."""

    def __init__(self, desc, k, w, b):
        super().__init__()
        self.desc = {key: v for key, v in desc.items() if key != "narrow"}
        self.r, self.s, self.d = desc["rows"], desc["side"], desc["input"]
        self.stem = desc["name"] == "stem"
        self.words = desc["words"]
        self.levels = desc["levels"]
        self.top = 15 - int(math.log2(self.levels + 1))
        scale = 2. ** k
        w = w.view(self.r, -1, self.d) / scale[:, None, None]
        self.coupled = desc.get("growth") == 4
        if self.coupled:
            # Rows sharing a color filter also share the power of two, which
            # keeps the expanded integers exactly separable.
            ids = blocks(torch.device("cpu"))
            lead = torch.stack([(ids == g).nonzero()[0, 0] for g in range(4)])
            self.register_buffer("source", torch.cat((lead[ids], lead.repeat(3))))
            self.register_buffer("block", ids.repeat(3))
            w = factored(w)
        self.w = nn.Parameter(w)
        self.register_buffer("mask", torch.ones_like(self.w))
        self.register_buffer("k", k)
        self.register_buffer("unit", torch.ones_like(k))
        self.anchor = desc["narrow"]["anchor"] if self.words else None
        b = b.view(len(b), self.r, -1) if self.words else b.view(1, self.r, 1)
        if self.words:
            groups = list(b.split([4, 12, 8, 20, 8, 2]))
            groups[self.anchor] = groups[self.anchor] - 32768
            # Four equal copies of each coat and world. Breed labels separate
            # the cats, matching with the nearest seed separates the scenes.
            groups[0] = groups[0].repeat_interleave(4, 0)
            groups[2] = groups[2].repeat_interleave(4, 0)
            # One style column per view. Drawn eyes turn together with the head.
            groups[5] = groups[5].repeat_interleave(5, 0)
            b = torch.cat(groups)
        else:
            b = b - 32768
        self.b = nn.Parameter(b / scale[None, :, None])

    def integer(self, k=None):
        k = self.k if k is None else k
        s = 2. ** k
        if self.coupled:
            w = expand(rounded(self.w * self.mask * s[self.source, None, None]))
        else:
            w = rounded(self.w * self.mask * s[:, None, None])
        b = self.b * s[None, :, None]
        if not self.words:
            return w, rounded(b)
        u = self.unit[None, :, None]
        narrow = rounded(b / u) * u
        parts = [rounded(a) if i == self.anchor else n
                 for i, (a, n) in enumerate(zip(b.split(GROUPS), narrow.split(GROUPS)))]
        return w, torch.cat(parts)

    @torch.no_grad()
    def canonical(self):
        """Move the common part of each narrow group into the anchor."""
        if not self.words:
            return
        groups = self.b.data.split(GROUPS)
        for i, g in enumerate(groups):
            if i != self.anchor:
                low = g.amin(0)
                g.sub_(low)
                groups[self.anchor].add_(low)

    @torch.no_grad()
    def certify(self, margin=MARGIN):
        """Largest exponent per row for which no input can overflow a lane."""
        self.canonical()
        best = torch.full_like(self.k, -1)
        units = torch.ones_like(self.unit)
        for k in range(self.top, 0, -1):
            kk = torch.full_like(self.k, k)
            if self.words:
                span = sum(g.amax(0) for i, g in enumerate(self.b.split(GROUPS)) if i != self.anchor)
                self.unit = (span.amax(1) * 2.**k / 249).ceil().clamp(min=1)
            w, b = self.integer(kk)
            neg, pos = 63 * w.clamp(max=0).sum(2), 63 * w.clamp(min=0).sum(2)
            parts = b.split(GROUPS) if self.words else [b]
            lo = (neg + sum(g.amin(0) for g in parts)).amin(1)
            hi = (pos + sum(g.amax(0) for g in parts)).amax(1)
            limit = 32768 * (1 - margin)
            ok = ((lo >= -limit) & (hi < limit) & (w.abs().amax((1, 2)) <= 127)
                  & (neg.amin(1) >= -65535) & (pos.amax(1) <= 65535) & (self.unit <= 256))
            take = ok & (best < 0)
            best[take] = k
            units[take] = self.unit[take]
        assert (best > 0).all(), self.desc["name"]
        if self.coupled:
            best = torch.stack([best[self.block == g].min() for g in range(4)])[self.block]
        self.k, self.unit = best, units

    def forward(self, x, ids):
        w, b = self.integer()
        if self.stem:
            v = F.linear(x, w.flatten(0, 1)).view(len(x), self.r, self.s, self.s)
        else:
            x = shifted(x, self.desc["shift"]) if self.desc["shift"] else x
            v = F.conv2d(x, w[:, 0, :, None, None])
        if self.words:
            v = v + b[ids].sum(1).view(len(x), self.r, self.s, self.s)
        else:
            v = v + b.view(1, -1, 1, 1)
        v = v / (2. ** self.k).view(1, -1, 1, 1)
        v = ste(v, v.floor())
        bounded = v.clamp(0, self.levels)
        if self.levels == 255:
            bounded = bounded + .04 * ((v - bounded) - (v - bounded).detach())
        if self.desc["shuffle"]:
            bounded = F.pixel_shuffle(bounded, self.desc.get("growth", 2))
        return bounded


def load_wardrobe(path=HERE / "scf6.bin"):
    buf = zlib.decompress(path.read_bytes())
    assert buf[:4] == b"SCF6"
    pos = 8 + int.from_bytes(buf[4:8], "little")
    desc = json.loads(buf[8:pos])
    lut = torch.tensor(list(buf[pos:pos + 256]), dtype=torch.float32)
    pos += 256
    layers = []

    def read(dtype, *shape):
        nonlocal pos
        a = np.frombuffer(buf, dtype, int(np.prod(shape)), pos).copy().reshape(shape)
        pos += a.nbytes
        return torch.from_numpy(a.astype(np.float32))

    for l in desc:
        r, s, d = l["rows"], l["side"], l["input"]
        k = read("u1", r)
        w = read("i1", r * s * s if l["name"] == "stem" else r, d)
        b = read("<u2", 54, r, s, s) if l["words"] else read("<u2", r)
        layers.append(Layer(l, k, w, b))
    assert pos == len(buf)
    return Generator(layers, lut)


class Generator(nn.Module):
    def __init__(self, layers, lut):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.register_buffer("lut", lut)
        self.cut = int((lut >= 32).nonzero()[0])

    def noise(self, n, variant=None):
        q = torch.randint(256, (n, 16), device=self.lut.device)
        if variant is not None:
            low = torch.randint(self.cut, (n, 2), device=q.device)
            high = torch.randint(self.cut, 256, (n, 2), device=q.device)
            bits = torch.stack((variant & 1, variant >> 1), 1).bool()
            q[:, 2:4] = torch.where(bits, high, low)
        return self.lut[q]

    @staticmethod
    def tags(y, z):
        bit = (z[:, :6] >= 32).long()
        ids = y + torch.tensor(OFFSETS, device=y.device)
        ids[:, 0] = 4*y[:, 0] + bit[:, 2] + 2*bit[:, 3]
        ids[:, 2] += 3*y[:, 2] + bit[:, 4] + 2*bit[:, 5]
        ids[:, 3] += 3*y[:, 3] + bit[:, 0] + 2*bit[:, 1]
        ids[:, 5] += 4*y[:, 5] + y[:, 3]
        return ids

    def forward(self, z, y):
        x, ids = z, self.tags(y, z)
        for layer in self.layers:
            x = layer(x, ids)
        return x

    def certify(self, margin=MARGIN):
        for l in self.layers:
            l.certify(margin)

    def density(self):
        return [round(float(((l.w * l.mask).abs() * 2. ** l.k.max() >= .5).float().mean()), 3) for l in self.layers]


@torch.no_grad()
def export(net, folder, step, extra=None):
    """Write the packed model, exact bounds and an independent fixture."""
    from PIL import Image
    net = deepcopy(net)
    net.certify(0.002)
    descs, blocks, certificate = [], [], []
    for l in net.layers:
        w, b = l.integer()
        desc = dict(l.desc)
        neg, pos = 63*w.clamp(max=0).sum(2), 63*w.clamp(min=0).sum(2)
        parts = list(b.split(GROUPS)) if l.words else [b]
        lo, hi = neg + sum(g.amin(0) for g in parts), pos + sum(g.amax(0) for g in parts)
        certificate.append(dict(low=int(lo.min()), high=int(hi.max()),
                                minDot=int(neg.min()), maxDot=int(pos.max())))
        if l.words:
            parts[l.anchor] = parts[l.anchor] + 32768
            desc["narrow"] = dict(anchor=l.anchor, units=l.unit.int().tolist())
        else:
            parts[0] = parts[0] + 32768
        b = torch.cat(parts)
        assert b.min() >= 0 and b.max() <= 65535
        descs.append(desc)
        blocks += [l.k.byte().cpu().numpy().tobytes(), w.flatten(0, 1).char().cpu().numpy().tobytes(),
                   b.cpu().numpy().astype("<u2").tobytes()]
    head = json.dumps(descs, separators=(",", ":")).encode()
    raw = b"SCF7" + len(head).to_bytes(4, "little") + head + net.lut.byte().cpu().numpy().tobytes() + b"".join(blocks)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(zlib.compress(raw, 9))
    meta = dict(runtime={}, policy={}, sha256=hashlib.sha256(raw).hexdigest(), steps=step,
                certificate=certificate, **(extra or {}))
    (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    # The same request twice in a row, so that the variety is visible.
    rng = np.random.default_rng(761)
    y = np.stack([rng.permutation(np.arange(32) % n) for n in (4, 12, 8, 5, 8, 2)], 1).repeat(2, 0)
    y = torch.tensor(y, device=net.lut.device)
    z = net.lut[torch.randint(256, (64, 16), generator=torch.Generator().manual_seed(761)).to(y.device)]
    was = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    x = net(z, y).byte().permute(0, 2, 3, 1).cpu().numpy()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = was
    (folder / "model.fixture.json").write_text(json.dumps(dict(y=y.tolist(), noise=z.int().tolist())) + "\n")
    (folder / "model.fixture.rgb").write_bytes(x.tobytes())
    Image.fromarray(x.reshape(8, 8, 128, 128, 3).transpose(0, 2, 1, 3, 4).reshape(1024, 1024, 3)).save(folder / "samples.png")
    return meta["sha256"]


def corpus(device, locator, strength=.7):
    parts = [np.load(f) for f in sorted(DATA.glob("part-?????.npz"))]
    x = torch.from_numpy(np.concatenate([p["x"] for p in parts])).to(device).permute(0, 3, 1, 2).contiguous()
    raw = torch.from_numpy(np.concatenate([p["y"] for p in parts])).to(device)
    # coat, headwear, world, pose, neckwear, style, variant, light
    pose = raw[:, 3]
    y = torch.stack((raw[:, 0], raw[:, 1], raw[:, 2], pose + (pose >= 2), raw[:, 4], raw[:, 5]), 1)
    variant = raw[:, 6]
    # Small integer translations towards the usual eye position for the hat
    # and pose. Nothing is resampled and no pixel comes from another image.
    obs = []
    for t in x.split(64):
        xy, conf = locator.locate(t.float() / 127.5 - 1)
        gap = xy[:, 1, :1] - xy[:, 0, :1]
        obs.append(torch.cat((xy.mean(1), conf.amin(1, keepdim=True), gap), 1))
    obs = torch.cat(obs)
    good = (obs[:, 2] > .7) & (obs[:, 3] > 14) & (obs[:, 3] < 52)
    key = 24*pose + 2*raw[:, 1] + raw[:, 5]
    total = torch.zeros(96, 3, device=device)
    total.index_add_(0, key, torch.cat((obs[:, :2], torch.ones_like(obs[:, :1])), 1) * good[:, None])
    goal = (total[:, :2] / total[:, 2:].clamp_min(1))[key]
    move = ((goal - obs[:, :2]) * strength).round().long().clamp(-12, 12) * good[:, None]
    axis = torch.arange(128, device=device)

    def reflect(c):
        return torch.where(c < 0, -c, torch.where(c > 127, 254 - c, c))
    for t, m in zip(x.split(64), move.split(64)):
        row = reflect(axis[None, :, None] - m[:, 1, None, None])
        col = reflect(axis[None, None, :] - m[:, 0, None, None])
        i = torch.arange(len(t), device=device)[:, None, None]
        t.copy_(t.permute(0, 2, 3, 1)[i, row, col].permute(0, 3, 1, 2))
    print("corpus", len(x), "eyes located", round(float(good.float().mean()), 3),
          "mean shift", round(float(move.abs().float().mean()), 2), flush=True)
    return x, y, variant


def batch(data, n, low=0):
    x, y, k = data
    i = torch.randint(low, len(x), (n,), device=x.device)
    # Mirroring splits the side pose into two views. Draw it more often to
    # keep left and right as well trained as the other three.
    more = torch.randint(low, len(x), (n, 4), device=x.device)
    side = (y[more, 3] == 1).float()
    first = more.gather(1, side.argmax(1, keepdim=True))[:, 0]
    swap = (torch.rand(n, device=x.device) < .2) & (side.sum(1) > 0) & (y[i, 3] != 1)
    i = torch.where(swap, first, i)
    flip = torch.rand(n, device=x.device) < .5
    a = x[i].float() / 127.5 - 1
    a = torch.where(flip[:, None, None, None], a.flip(3), a)
    t = y[i].clone()
    t[:, 3] = torch.where((t[:, 3] == 1) & flip, 2, t[:, 3])
    # The last layer draws color at half resolution, like most video formats.
    # The critics must not learn to spot that.
    fine = a - F.interpolate(F.avg_pool2d(a, 2), scale_factor=2)
    a = (a - fine + (fine * a.new_tensor([.299, .587, .114])[:, None, None]).sum(1, True)).clamp(-1, 1)
    return a.contiguous(memory_format=torch.channels_last), t, k[i]


class Words(nn.Module):
    """Projection of the known labels, including the hidden variant."""

    def __init__(self, width):
        super().__init__()
        self.table = nn.ModuleList(sn(nn.Embedding(n, width)) for n in LABELS)

    def forward(self, t):
        return sum(e(t[:, i]) for i, e in enumerate(self.table))


class Critic(nn.Module):
    """Three DINO levels. Scores realism and agreement with the request."""

    def __init__(self, width=160):
        super().__init__()
        self.inp = nn.ModuleList(sn(nn.Linear(384, width)) for _ in range(3))
        self.loc = nn.ModuleList(sn(nn.Linear(width, width)) for _ in range(3))
        self.patch = nn.ModuleList(sn(nn.Linear(width, 1)) for _ in range(3))
        self.whole = nn.ModuleList(sn(nn.Linear(2*width, width)) for _ in range(3))
        self.score = nn.ModuleList(sn(nn.Linear(width, 1)) for _ in range(3))
        self.words = nn.ModuleList(Words(width) for _ in range(3))

    def forward(self, features, t):
        out = []
        for i, f in enumerate(features):
            h = F.leaky_relu(self.inp[i](f), .2)
            p = F.leaky_relu(self.loc[i](h[:, 1:]), .2)
            e = self.words[i](t)
            g = F.leaky_relu(self.whole[i](torch.cat((h[:, 0], h[:, 1:].mean(1)), 1)), .2)
            out += [self.patch[i](p).squeeze(2) + .15*(p * e[:, None]).sum(2),
                    self.score[i](g) + (g * e).sum(1, keepdim=True)]
        return out

    def loss(self, real, fake, t):
        r, f = self(real, t), self([v.detach() for v in fake], t)
        return torch.stack([F.relu(1 - a).mean() + F.relu(1 + b).mean() for a, b in zip(r, f)]).mean()

    def penalty(self, fake, t):
        return -torch.stack([s.mean() for s in self(fake, t)]).mean()


class Eyes(nn.Module):
    """Both eyes in one window, checked against the eye colour of the cat."""

    def __init__(self):
        super().__init__()
        layers, d = [], 6
        for i, width in enumerate((32, 48, 64, 96)):
            a, b = (4, 2) if i else (3, 1)
            layers += [sn(nn.Conv2d(d, width, a, b, padding=1)), nn.LeakyReLU(.2)]
            d = width
        self.body = nn.Sequential(*layers, nn.Flatten(), sn(nn.Linear(96*9, 96)), nn.LeakyReLU(.2))
        self.out = sn(nn.Linear(96, 1))
        self.cat = sn(nn.Embedding(16, 96))
        self.wear = sn(nn.Embedding(24, 96))

    def forward(self, x, t):
        h = self.body(x)
        return self.out(h).squeeze(1) + (h * (self.cat(t[:, 0]) + self.wear(2*t[:, 1] + t[:, 5]))).sum(1)

    def loss(self, real, fake, t):
        return F.relu(1 - self(real, t)).mean() + F.relu(1 + self(fake.detach(), t)).mean()


def similar(real, fake):
    """Match whole-image meaning and nearby patches, not exact positions."""
    terms = []
    for a, b in zip(real, fake):
        a, b = F.normalize(a.float(), dim=2), F.normalize(b.float(), dim=2)
        m = torch.bmm(a[:, 1:], b[:, 1:].transpose(1, 2))
        flex = .5*(m.amax(1).mean() + m.amax(2).mean())
        fixed = m.diagonal(dim1=1, dim2=2).mean()
        terms.append(1 - (.31*(a[:, 0]*b[:, 0]).sum(1).mean() + .43*flex + .26*fixed))
    return torch.stack(terms).mean()


class Usage:
    """How often each hidden pose and scene was trained lately."""

    def __init__(self, device):
        self.pose = torch.full((10, 4), .25, device=device)
        self.scene = torch.full((8, 4), .25, device=device)

    @staticmethod
    def codes(z):
        bit = (z >= 32).long()
        return bit[:, 0] + 2*bit[:, 1], bit[:, 4] + 2*bit[:, 5]

    def price(self, y, z):
        a, b = self.codes(z)
        return ((4*self.pose[5*y[:, 5] + y[:, 3], a]).clamp(.1, 4)
                * (4*self.scene[y[:, 2], b]).clamp(.1, 4)).sqrt()

    def update(self, y, z, rate=.02):
        for table, row, code in zip((self.pose, self.scene), (5*y[:, 5] + y[:, 3], y[:, 2]), self.codes(z)):
            seen = torch.zeros_like(table).index_put_((row, code), torch.ones_like(row, dtype=table.dtype), True)
            table.lerp_(seen / seen.sum(1, keepdim=True).clamp(min=1),
                        (rate*seen.sum(1, keepdim=True)).clamp(max=.5))


def nearest(net, real, y, variant, choices, usage):
    """Match every drawing with the closest of several seeds.

    A random pairing teaches the network to average its seeds away. Here a seed
    is only pulled toward drawings it already resembles, so layouts of one
    request stay spread over the seeds. The breed bits are never exchanged.
    Rarely matched variants become cheaper, and a quarter of the drawings keep
    a random seed, so that no seed a buyer may get is left untrained.
    """
    n = len(y)
    if choices == 1:
        return net.noise(n, variant)
    z = net.noise(n*choices, variant.repeat(choices))
    with torch.no_grad():
        small = F.avg_pool2d(net(z, y.repeat(choices, 1)) / 127.5 - 1, 8)
        goal = F.avg_pool2d(real, 8).repeat(choices, 1, 1, 1)
        far = (small - goal).square().mean((1, 2, 3)) * usage.price(y.repeat(choices, 1), z)
        best = far.view(choices, n).argmin(0)
        best[torch.rand(n, device=y.device) < .25] = 0
        z = z.view(choices, n, -1)[best, torch.arange(n, device=y.device)]
        usage.update(y, z)
    return z


def prune(net, targets, rate, starts=None):
    """Keep the strongest connections. rate runs from 0 (as started) to 1."""
    for l, goal, begin in zip(net.layers, targets, starts or [1.]*len(targets)):
        if goal >= 1:
            continue
        keep = begin - max(0., begin - goal) * rate
        score = (l.w.detach() * l.mask).abs()
        n = max(1, int(score.numel() * keep))
        l.mask = (score >= score.flatten().kthvalue(score.numel() - n + 1).values).float()


def train(args):
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    folder = CACHE / args.name
    folder.mkdir(parents=True, exist_ok=True)
    eyes_at = load_locator(device, CACHE / "eyes.pt")
    face_at = load_locator(device, CACHE / "face.pt")
    data = corpus(device, eyes_at)
    net = load_wardrobe().to(device)
    net.certify()
    # Which old connections were cut. They may come back during the first part.
    if args.regrow == 0:
        for l in net.layers:
            l.mask = (l.w != 0).float()
    vision = Vision().to(device)
    critic, eyes = Critic().to(device), Eyes().to(device)
    detail, face = DetailCritic().to(device), PortraitCritic().to(device)
    critics = nn.ModuleList([critic, eyes, detail, face]).to(memory_format=torch.channels_last)
    head = net.layers[-1]
    groups = [dict(params=[l.w for l in net.layers if l is not head], lr=args.lr),
              dict(params=[head.w], lr=4*args.lr),
              dict(params=[l.b for l in net.layers if l is not head], lr=args.blr),
              dict(params=[head.b], lr=4*args.blr)]
    base = [g["lr"] for g in groups]
    opt = torch.optim.Adam(groups, betas=(0., .99), fused=True)
    disc = torch.optim.Adam(critics.parameters(), lr=args.dlr, betas=(0., .99), fused=True)
    ema = deepcopy(net).requires_grad_(False)
    state = folder / "training.pt"
    begin = 0
    if args.resume and state.exists():
        saved = torch.load(state, map_location=device, weights_only=True)
        for a, key in ((net, "net"), (ema, "ema"), (critics, "critics"), (opt, "opt"), (disc, "disc")):
            a.load_state_dict(saved[key])
        begin = saved["step"]
    targets = [1., *args.density]
    starts = [float(l.mask.mean()) for l in net.layers]
    assert len(targets) == len(net.layers)
    logs, start = [], time.monotonic()
    usage = Usage(device)
    n = args.batch
    for step in range(begin + 1, args.steps + 1):
        scale = min(1., step/200) * (.08 + .92*.5*(1 + math.cos(math.pi*step/args.steps)))
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr*scale
        real, y, variant = batch(data, n, VALIDATION)
        t = y.clone()
        t[:, 0] = 4*y[:, 0] + variant
        z = nearest(net, real, y, variant, args.choices, usage)
        fake = net(z, y).contiguous(memory_format=torch.channels_last) / 127.5 - 1
        frame = vision.frame(n, .3)
        with torch.no_grad():
            coords = centers(eyes_at, torch.cat((real, fake)))
        jitter = torch.randint(-2, 3, (n, 1, 2), device=device)
        gt, pred = coords.chunk(2)
        good_eyes, own_eyes = windows(real, gt + jitter), windows(fake, pred + jitter)
        predicted, actual, measured = portrait_pairs(face_at, fake, real)
        with torch.autocast(device, dtype=torch.bfloat16):
            with torch.no_grad():
                target = vision(real, frame)
            seen = vision(fake, frame)
            critics.requires_grad_(True)
            dl = (critic.loss(target, seen, t) + eyes.loss(good_eyes, own_eyes, t)
                  + detail.loss(fake, real) + face.loss(actual, predicted))
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        critics.requires_grad_(False)
        with torch.autocast(device, dtype=torch.bfloat16):
            terms = dict(
                similar=args.semantics*similar(target, seen),
                critic=args.adversary*critic.penalty(seen, t),
                eyes=-args.eyes*eyes(own_eyes, t).mean(),
                detail=-args.detail*detail(fake).mean(),
                face=-args.face*face(predicted).mean())
        terms.update(
            shape=.6*proportions(measured, y),
            tone=.9*(F.avg_pool2d(fake, 16) - F.avg_pool2d(real, 16)).abs().mean(),
            edges=4*local_edges(fake, real), contour=1.5*contour_loss(fake, real),
            grid=args.grid*(lattice(fake, real, 8) + lattice(fake, real, 4)
                            + seams(fake, real, 4) + .5*seams(fake, real, 8)))
        gl = sum(terms.values())
        opt.zero_grad(set_to_none=True)
        gl.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 20.)
        opt.step()
        with torch.no_grad():
            if step % 50 == 0:
                a, b = args.regrow, args.pruned
                if step >= a and args.regrow:
                    prune(net, targets, min(1., (step - a) / max(1, b - a)), starts)
                net.certify()
                for e, l in zip(ema.layers, net.layers):
                    e.k, e.unit, e.mask = l.k.clone(), l.unit.clone(), l.mask.clone()
            else:
                for l in net.layers:
                    l.canonical()
            decay = min(args.ema, 1 - 1/(step - begin + 1))
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 1 - decay)
            for l in ema.layers:
                l.canonical()
        logs.append(torch.stack([dl.detach(), *(v.detach() for v in terms.values())]))
        if step % args.log == 0:
            v = torch.stack(logs).mean(0)
            assert torch.isfinite(v).all()
            logs = []
            print(step, "d", round(v[0].item(), 3), *(f"{k} {u:.3f}" for k, u in zip(terms, v[1:].tolist())),
                  "density", net.density(), f"{1000*(time.monotonic()-start)/(step-begin):.0f} ms", flush=True)
        if step % args.every == 0 or step == args.steps:
            sha = export(ema, folder / f"step-{step}", step)
            torch.save(dict(step=step, net=net.state_dict(), ema=ema.state_dict(), critics=critics.state_dict(),
                            opt=opt.state_dict(), disc=disc.state_dict()), state)
            print("exported", step, sha, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="breeds-a")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2512)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--blr", type=float, default=.03)
    ap.add_argument("--dlr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=.998)
    ap.add_argument("--semantics", type=float, default=11.)
    ap.add_argument("--adversary", type=float, default=1.5)
    ap.add_argument("--eyes", type=float, default=.45)
    ap.add_argument("--detail", type=float, default=.4)
    ap.add_argument("--face", type=float, default=.4)
    ap.add_argument("--grid", type=float, default=6.)
    ap.add_argument("--choices", type=int, default=6, help="Seeds tried per drawing")
    ap.add_argument("--regrow", type=int, default=3000, help="Steps with every connection allowed")
    ap.add_argument("--pruned", type=int, default=9000)
    ap.add_argument("--density", type=float, nargs=4, default=[.34, .30, .33, .5])
    ap.add_argument("--log", type=int, default=100)
    ap.add_argument("--every", type=int, default=2000)
    train(ap.parse_args())
