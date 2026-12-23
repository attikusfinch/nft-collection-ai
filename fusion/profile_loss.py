"""Compare distributions of edge profiles in real and synthesized images.

Normalize the peak slope by local contrast to separate edge width from
exposure. Score reversals in the same windows to discourage sharpening
halos and isolated spikes. The grid stride samples all JPEG block phases.
"""
import torch
import torch.nn.functional as F


def profiles(y):
    # A three-pixel perpendicular smoothing suppresses single dots. For
    # a straight step the peak / total ratio equals inverse ramp width.
    y = F.avg_pool2d(y, (3, 1), stride=(3, 1))
    slope = (y[..., 1:] - y[..., :-1]).abs()
    peak = F.max_pool2d(slope, (1, 9), (1, 3))
    total = F.avg_pool2d(slope, (1, 9), (1, 3)) * 9
    net = (y[..., 9::3] - y[..., :-9:3]).abs()
    importance = net / (net + .15)
    width = peak / (total + .055)
    ripple = (total - net).clamp_min(0) / (total + .055)
    return torch.cat((width * importance, ripple * importance, peak), 1)


def edge_profiles(fake, real):
    with torch.autocast(device_type=fake.device.type, enabled=False):
        rgb = torch.cat((fake, real)).float()
        y = rgb[:, :1] * .299 + rgb[:, 1:2] * .587 + rgb[:, 2:] * .114
        # Preserve direction information, particularly the thin vertical
        # strokes of spectacles, and compare image-wide distributions.
        p = torch.cat((profiles(y), profiles(y.transpose(2, 3))), 1)
        a, b = (t.transpose(0, 1).flatten(1).sort(dim=1).values for t in p.chunk(2))
        scale = b.mean(1).clamp_min(.03)
        return ((a - b).abs().mean(1) / scale).mean()
