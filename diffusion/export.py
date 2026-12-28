"""Integer training arithmetic, pruning and the exporter for TVM.

After `harden` every forward pass uses the numbers that TVM stores: int8
weights over 2**k, int16 biases and byte-packed word tables. The trained
network is therefore the exported one. Lane bounds are certified for every
expert, step, site and combination of words.
"""
import hashlib, json, struct
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from layers import SIZES, Bank, shifted, ste

ANCHOR, MARGIN = 5, .004


def expand(w):
    """28 shared filters to the 48 RGB rows. Channel order R16 G16 B16."""
    i = torch.arange(16, device=w.device)
    ids = (i // 8)*2 + (i % 4)//2
    return torch.cat([w[:16] + w[16 + 4*c + ids] for c in range(3)])


def narrow(words, u):
    """Round word columns so that five groups fit in one byte sum per site."""
    parts = list(words.split(SIZES))
    for g, v in enumerate(parts):
        if g != ANCHOR:
            low = v.amin(0).round()
            parts[g] = ((v - low)/u).round().clamp(min=0)*u + low
        else:
            parts[g] = v.round()
    return torch.cat(parts)


def peaks(words, u):
    return sum(((v - v.amin(0).round())/u).round().amax(0) for g, v in enumerate(words.split(SIZES)) if g != ANCHOR).amax((1, 2))


class Integer:
    """Keeps the exponents and word units of one layer and patches its raw()."""

    def __init__(self, layer, rgb=False, skip=None):
        self.l, self.rgb, self.skip = layer, rgb, skip
        self.bank = isinstance(layer, Bank)
        layer.raw = self.raw
        self.update()

    def weights(self):
        return self.l.matrix() if self.bank else (self.l.w*self.l.mask)[None]

    @torch.no_grad()
    def integers(self, k):
        s = 2.**k[:, None, None]
        w, b = (self.weights()*s[:, :, 0]).round(), (self.l.b*s).round()
        words = unit = skip = None
        if self.l.words is not None:
            v = self.l.words*s
            unit = (sum(p.amax(0)-p.amin(0) for g, p in enumerate(v.split(SIZES)) if g != ANCHOR).amax((1, 2))/255).ceil().clamp(min=1)
            for _ in range(8):
                unit = torch.where(peaks(v, unit[:, None, None]) > 255, unit+1, unit)
            words = narrow(v, unit[:, None, None])
        if self.skip is not None:
            skip = (self.skip[..., 0, 0]*s[:, 0, 0]).round()
        return w, b, words, unit, skip

    def bounds(self, w, b, words, skip):
        """Range of every row over all inputs, before the shift by k."""
        neg, pos = 63*w.clamp(max=0).sum(2), 63*w.clamp(min=0).sum(2)
        lo, hi = b.flatten(2), b.flatten(2)
        if words is not None:
            lo = lo + sum(g.amin(0) for g in words.split(SIZES)).flatten(1)
            hi = hi + sum(g.amax(0) for g in words.split(SIZES)).flatten(1)
        lo, hi = lo.amin(2), hi.amax(2)
        if self.bank:
            m = len(neg)//len(b)
            neg, pos = neg.view(len(b), m, -1).amin(1), pos.view(len(b), m, -1).amax(1)
        if skip is not None:
            lo, hi = lo - 32*skip + 63*skip.clamp(max=0), hi - 32*skip + 63*skip.clamp(min=0)
        return (neg+lo).amin(0), (pos+hi).amax(0)

    @torch.no_grad()
    def update(self, margin=MARGIN):
        n, top = self.weights().shape[1], 7 if self.rgb else 9
        best = torch.full((48 if self.rgb else n,), -1., device=self.l.b.device)
        for k in range(top, -1, -1):
            w, b, words, unit, skip = self.integers(torch.full((n,), float(k), device=best.device))
            if self.rgb:
                w, b = expand(w[0])[None], expand(b[0])[None]
            lo, hi = self.bounds(w, b, words, skip)
            ok = (lo >= -32768*(1-margin)) & (hi <= 32767*(1-margin)) & (w.abs().amax((0, 2)) <= 127)
            if unit is not None: ok &= unit <= 256
            if skip is not None: ok &= skip.abs().amax(0) <= 127
            best[ok & (best < 0)] = k
        assert (best >= 0).all(), "row without a safe exponent"
        if self.rgb:
            i = torch.arange(16, device=best.device)
            ids = (i // 8)*2 + (i % 4)//2
            block = torch.stack([best.view(3, 16)[:, ids == g].min() for g in range(4)])
            self.k48 = block[ids].repeat(3)
            best = torch.cat((block[ids], block.repeat(3)))
        self.k = best
        self.unit = self.integers(best)[3]

    def raw(self, x, ids=None, t=None, y=None):
        l, s = self.l, 2.**self.k[:, None, None]
        r = lambda v, q: ste(v, (v*q).round()/q)
        if not self.bank:
            return F.conv2d(shifted(x, l.shift, l.repeat), r(l.w*l.mask, s[:, :, 0])[:, :, None, None]) + r(l.b, s)
        k = t if l.route is None else t*SIZES[l.route] + y[:, l.route]
        n, d, h, w = x.shape
        v = torch.bmm(r(l.matrix(), s[:, :, 0])[k], shifted(x, l.shift).flatten(2)).view(n, -1, h, w) + r(l.b, s)[t]
        if l.words is not None:
            v = v + ste(l.words, narrow(l.words*s, self.unit[:, None, None])/s)[ids].sum(1)
        return v


def rows(net):
    d, e = net.net, net.dec
    out = dict(L1=d.l1, MID=d.mid, L2=d.l2, L3=d.l3)
    if e.pre is not None: out["PRE"] = e.pre
    out["UP1"] = e.up1
    if e.mid is not None: out["MIX"] = e.mid
    return dict(out, UP2=e.up2, RGB=e.rgb)


def harden(net):
    q = {n: Integer(l, n == "RGB", net.net.skip if n == "L3" else None) for n, l in rows(net).items()}
    d, z = net.net, q["L3"]
    d.integer_skip = lambda t: ste(d.skip, (d.skip*2.**z.k[:, None, None]).round()/2.**z.k[:, None, None])[t]
    return q


@torch.no_grad()
def prune(net, share):
    """Keep the largest weights of every matrix. share: name -> density."""
    for n, l in rows(net).items():
        if n not in share: continue
        w = ((l.shared + l.w) if isinstance(l, Bank) else l.w[None]).abs()
        w = w/w.square().mean(2, keepdim=True).sqrt().clamp(min=1e-6)**.5   # rows with small gain keep a few taps
        keep = max(1, round(share[n]*w[0].numel()))
        cut = w.flatten(1).kthvalue(w[0].numel()-keep+1, 1).values[:, None, None]
        m = (w >= cut).float()
        l.mask.copy_(m if isinstance(l, Bank) else m[0])


@torch.no_grad()
def density(net, q):
    return {n: round(float((i.weights()*2.**i.k[:, None]).round().ne(0).float().mean()), 3) for n, i in q.items()}


@torch.no_grad()
def export(net, q, path):
    magic = b"SCD3" if net.dec.fine else b"SCD2"
    R, d = rows(net), net.net
    heads, body = [], []
    i16 = lambda v: v.cpu().numpy().astype("<i2").tobytes()
    for name, l in R.items():
        i = q[name]; i.update()
        w, b, words, unit, skip = i.integers(i.k)
        k = i.k
        assert max(v.abs().max() for v in (b, *([] if words is None else [words]))) < 32768
        if i.rgb: w, b, k = expand(w[0])[None], expand(b[0])[None], i.k48
        body += [k.byte().cpu().numpy().tobytes(), w.char().cpu().numpy().tobytes(), i16(b.flatten(2))]
        h = dict(name=name, shift=l.shift, words=words is not None)
        if i.bank:
            body.append(i16(words.flatten(2)))
            h.update(route=l.route, narrow=dict(anchor=ANCHOR, units=unit.int().tolist()))
        elif not i.rgb: h["place"] = b.shape[-1] > 1
        if getattr(l, "repeat", False): h["edge"] = "repeat"
        if skip is not None: body.append(skip.char().cpu().numpy().tobytes())
        heads.append(h)
    head = dict(C=net.c, H1=R["L1"].b.shape[1], H2=R["L2"].b.shape[1], U=d.u, V=R["MID"].b.shape[1]//4, A=R["UP1"].w.shape[0]//(1 if net.dec.fine else 4), B=R["UP2"].w.shape[0]//4, T=len(net.schedule)+1, p=list(net.ratios), layers=heads)
    if net.dec.fine: head["fine"] = 2
    if net.dec.pre is not None: head["E"] = R["PRE"].w.shape[0]
    j = json.dumps(head, separators=(",", ":")).encode()
    raw = magic + struct.pack("<I", len(j)) + j + b"".join(body)
    Path(path).write_bytes(raw)
    return len(raw)


def chain_noise(seed, draw, c):
    """The exact SHA-256 noise of the contract."""
    out = np.zeros((c, 8, 8), np.float32)
    for phase in range(4):
        for ch in range(c):
            h = hashlib.sha256(struct.pack(">QBBB", seed, draw, phase, ch)).digest()
            for i in range(16):
                a, b = h[30-2*i], h[31-2*i]
                out[ch, 2*(i >> 2) + (phase >> 1), 2*(i % 4) + phase % 2] = 2 + (a >> 4) + (a & 15) + (b >> 4) + (b & 15)
    return out
