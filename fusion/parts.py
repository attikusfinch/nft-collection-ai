"""Training-only supervision of pupils, nose pad and mouth at native scale.

Each triplet is sampled from one image in a common coordinate frame.
Jitter and the view convention are shared. The negative controls use the
same sampler as real images but perturb one eye and the nose independently.
The critic must recognize shape errors even with authentic fur texture.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as sn

from face import axes, gray


def sample(x, p, y, jitter, distortion=None):
    """Read three independent windows. Positions are in the 128px frame."""
    assert x.size(-1) in (128, 256)
    assert p.shape == (len(x), 4, 2)
    center, width, basis = axes(p.detach())
    radius = width.clamp(18, 44)
    r = (torch.arange(32, device=x.device, dtype=torch.float) - 15.5) / 32
    v, u = torch.meshgrid(r, r, indexing="ij")
    # Include the chin-side junction of the mouth below the nose.
    lattice = torch.stack((u, v), -1).view(1, 1, 1024, 2) * .79
    field = lattice * (1 + jitter[:, None, None, 2:]) + jitter[:, None, None, :2]
    field = field + field.new_tensor([[0., 0.], [0., 0.], [0., .066]])[None, :, None, :]
    if distortion is not None:
        field = field @ distortion
    grid = p.detach()[:, :3, None, :] + radius[:, None, None, None] * (field @ basis[:, None])
    grid = (grid.reshape(len(x), 96, 32, 2) - 63.5) / 64
    parts = F.grid_sample(x.float(), grid, padding_mode="reflection", align_corners=False)
    parts = parts.view(len(x), 3, 3, 32, 32).transpose(1, 2)
    # A right-facing portrait is the reflection of a left-facing one.
    other = parts[:, [1, 0, 2]].flip(-1)
    return torch.where((y[:, 3] == 2)[:, None, None, None, None], other, parts)


def distort(n, device):
    """Warp one pupil and the slant of the muzzle for negative controls."""
    r = torch.rand(n, 3, 4, device=device)
    sign = (r[:, :, 0] > .5).float()*2 - 1
    angle = (.36 + .45*r[:, :, 1]) * sign
    # Vary aspect ratio as well as shear. All matrices are nonsingular.
    a = .60 + .25*r[:, :, 2]
    b = 1.08 + .38*r[:, :, 3]
    raw = torch.stack((a, angle, angle * -.31, b), 2).view(n, 3, 2, 2)
    mask = torch.ones(n, 3, device=device, dtype=torch.bool)
    mask[:, 0] = r[:, 0, 0] > .5
    mask[:, 1] = ~mask[:, 0]
    return torch.where(mask[:, :, None, None], raw, torch.eye(2, device=device)), mask


def triplets(generated, real, measured, y):
    n = len(y)
    with torch.autocast(device_type=generated.device.type, enabled=False):
        fake_p, real_p = measured[0].chunk(2)
        t = torch.rand(n, 3, device=real.device) - .5
        jitter = t * t.new_tensor((.075, .075, .17))
        proposed = sample(generated, fake_p, y, jitter)
        with torch.no_grad():
            bad, mask = distort(n, real.device)
            good = sample(real, real_p, y, jitter)
            control = sample(real, real_p, y, jitter, bad)
        return proposed, good, control, mask


def lines(rgb):
    """Local contrast and signed edges, robust to different key lights."""
    n = rgb.size(0)
    lum = gray(rgb.flatten(0, 1).float())
    y = F.avg_pool2d(lum, 4, 2, 1)
    mean = F.avg_pool2d(y, 7, 1, 3, count_include_pad=False)
    detail = y - mean
    std = F.avg_pool2d(detail.square(), 7, 1, 3, count_include_pad=False)
    normalized = detail * torch.rsqrt(std + .009)
    # The central area is most diagnostic. Do not match the hat or the
    # far end of a whisker against an independently sampled portrait.
    w = torch.arange(16, device=y.device) - 7.5
    weight = torch.exp(-.018 * (w[:, None].square()+w[None, :].square()))
    return (weight * normalized).view(n, 3, 16, 16)


def shape_loss(parts, measured):
    proposed, good = parts[:2]
    with torch.autocast(device_type=proposed.device.type, enabled=False):
        a, b = lines(torch.cat((proposed, good))).chunk(2)
        # Match only the broad strokes. The comparison is per part so
        # a bright eye cannot compensate for a barely visible nose.
        u, v = [F.avg_pool2d(t, 3, 1).flatten(2) for t in (a, b)]
        misaligned = 1 - F.cosine_similarity(u, v, dim=2, eps=.15)
        contrast = torch.relu(.8 * v.norm(dim=2) - u.norm(dim=2))
        gap = misaligned + .12 * contrast
        weight = gap.new_tensor((.275, .275, .45))
        valid = measured[1].view(2, -1).all(0).float()
        return ((gap * weight).sum(1) * valid).sum() / valid.sum().clamp_min(1)


class PartCritic(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        d = 4
        for k in (24, 40, 56):
            layers.extend((sn(nn.Conv2d(d, k, 4, stride=2, padding=1)), nn.LeakyReLU(.2)))
            d = k
        self.tower = nn.Sequential(*layers, nn.Flatten(), sn(nn.Linear(d*16, 64)), nn.LeakyReLU(.2))
        self.classify = sn(nn.Linear(64, 3))
        self.joint = nn.Sequential(sn(nn.Linear(64*3+6, 96)), nn.LeakyReLU(.2), sn(nn.Linear(96, 1)))

    def forward(self, parts, y):
        x = parts.flatten(0, 1).float()
        lum = gray(x)
        band = lum - F.avg_pool2d(lum, 9, 1, 4, count_include_pad=False)
        feat = self.tower(torch.cat((x, 2.2*band), 1).contiguous(memory_format=torch.channels_last))
        feat = feat.view(len(parts), 3, 64)
        region = self.classify(feat).diagonal(dim1=1, dim2=2)
        view = (y[:, 3] == 1) | (y[:, 3] == 2)
        cond = torch.stack((view, y[:, 3] == 4, y[:, 0] == 1, y[:, 1] == 2,
                            y[:, 5] == 1, y[:, 5] == 2), 1).float()
        joint = self.joint(torch.cat((feat.flatten(1), cond*2 - 1), 1))
        return torch.cat((region, joint), 1)

    def loss(self, parts, y):
        proposed, good, control, mask = parts
        a, b, c = self(torch.cat((good, proposed.detach(), control)), y.repeat(3, 1)).chunk(3)
        affected = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
        wrong = (F.relu(1 + c) * affected).sum() / affected.sum()
        return F.relu(1 - a).mean() + .72 * F.relu(1 + b).mean() + .28 * wrong
