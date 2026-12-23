"""Sliced Wasserstein losses for local texture and binocular features.

Only distributions over training examples are compared. The random test
filters, eye crops and example order play no role in the exported model.
"""
import torch
from torch.nn import functional as F


def luma(x):
    return .299 * x[:, :1] + .587 * x[:, 1:2] + .114 * x[:, 2:]


def distribution(a, b, floor):
    a = a.sort(1).values
    b = b.sort(1).values
    scale = b.abs().mean(1).detach().clamp_min(floor)
    return ((a - b).abs().mean(1) / scale).mean()


def patches(x, stride, filters):
    # Use the same projections for real and generated windows. Randomize
    # their spacing relative to an 8px block by using a coprime stride.
    t = F.conv2d(x, filters, stride=stride)
    a, b = (v.transpose(0, 1).flatten(1) for v in t.chunk(2))
    return distribution(a, b, .04)


def strokes(fake, real, directions=24):
    with torch.autocast(device_type=fake.device.type, enabled=False):
        x = torch.cat((fake, real)).float()
        y = luma(x)
        # Suppress the DC component separately in luminance and colour.
        # High-pass projections distinguish fine hair from a soft region
        # with a sharp discontinuity at every block boundary.
        x = torch.cat((y, .6 * (x[:, :1] - y), .6 * (x[:, 2:] - y)), 1)
        f = torch.randn(directions, 3, 7, 7, device=x.device)
        h = f[:directions // 2]
        h.sub_(F.avg_pool2d(h, 3, 1, 1, count_include_pad=False))
        f.sub_(f.mean((2, 3), keepdim=True))
        f = F.normalize(f.flatten(1), dim=1).view_as(f)
        step = 5 if x.size(-1) >= 192 else 3
        return .72 * patches(x, step, f) + .28 * patches(F.avg_pool2d(x, 2), 3, f)


def binocular(fake, real, directions=192):
    # Use jointly localized, oppositely oriented views from EyeCritic.
    # A projection mixes signals across both crops, including reflections,
    # rather than enforcing an arbitrary hand-drawn iris geometry.
    with torch.autocast(device_type=fake.device.type, enabled=False):
        x = torch.cat((fake, real)).float()
        eyes = torch.cat([luma(t) for t in x.chunk(2, 1)], 1)
        base = F.avg_pool2d(eyes, 2)
        high = base - F.avg_pool2d(base, 3, 1, 1, count_include_pad=False)
        feat = torch.cat((base - base.mean((2, 3), keepdim=True), 2.5 * high), 1)
        v = feat.flatten(1)
        w = torch.randn(directions, v.size(1), device=x.device)
        a, b = (F.normalize(w, dim=1) @ v.T).chunk(2, 1)
        return distribution(a, b, .18)
