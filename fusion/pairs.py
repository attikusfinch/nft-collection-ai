"""A training-only discriminator for two independent draws of one prompt.

A single-image critic cannot see that a conditional generator uses only one
face per prompt. Pair two different teacher seeds of the same description.
Labels are used to sample pairs, never given to the pair critic.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as sn

from data import label_view


def partners(data):
    """All alternative images with exactly the same pre-mirror labels."""
    pixels, labels, views, _ = data
    groups = {}
    for i, (row, view) in enumerate(zip(labels.tolist(), views.tolist())):
        groups.setdefault((*row, view), []).append(i)
    size = len(next(iter(groups.values())))
    if size < 2 or any(len(group) != size for group in groups.values()):
        raise ValueError("Paired training requires balanced rounds, a multiple of four, at least eight")
    other = torch.empty((len(labels), size - 1), dtype=torch.long)
    for group in groups.values():
        for j, i in enumerate(group):
            other[i] = torch.tensor(group[j+1:] + group[:j])
    return other.to(pixels.device)


def draw_pairs(data, alternatives, n):
    pixels, labels, views, _ = data
    device = pixels.device
    assert n % 2 == 0
    m = n // 2
    a = torch.randint(len(pixels), (m,), device=device)
    b = alternatives[a, torch.randint(alternatives.size(1), (m,), device=device)]
    ids = torch.cat([a, b])
    flip = torch.rand(n, device=device) < 0.5
    # A side view needs the same reflection for both partners.
    flip = torch.cat((flip[:m], torch.where(views[a] == 1, flip[:m], flip[m:])))
    x = torch.index_select(pixels, 0, ids).float().mul_(1 / 127.5).sub_(1)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    y = labels[a]
    v = label_view(views[a], flip[:m])
    y = torch.cat((y[:, :3], v[:, None], y[:, 3:]), 1).repeat(2, 1)
    return x.contiguous(memory_format=torch.channels_last), y


def features(x):
    # Keep global and central differences, smoothing out single-pixel noise.
    x = F.avg_pool2d(x.float(), x.size(-1) // 64)
    crop = F.avg_pool2d(x[:, :, 12:52, 12:52], 3, 1, 1)[:, :, 4:-4, 4:-4]
    a, b = torch.cat((F.avg_pool2d(x, 2), crop), 1).chunk(2)
    return torch.cat(((a+b)*0.5, (a-b).abs()), 1).contiguous(memory_format=torch.channels_last)


class PairCritic(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        width = 12
        for size in (32, 48, 80, 96):
            blocks += [sn(nn.Conv2d(width, size, 4, stride=2, padding=1)), nn.LeakyReLU(0.2)]
            width = size
        self.layers = nn.Sequential(*blocks, nn.Flatten(), sn(nn.Linear(width * 4, 1)))

    def forward(self, x):
        return self.layers(x).flatten()

    def loss(self, prior, real):
        f = torch.cat((features(real), features(prior.detach())))
        a, b = self(f).chunk(2)
        return F.relu(1 - a).mean() + F.relu(1 + b).mean()

    def penalty(self, prior):
        return -self(features(prior)).mean()
