"""Offline multi-scale critics and texture checks for native 128px output.

The global critic sees the complete image at 64px. A second network sees
random native-resolution windows, including the eyes. The latter can tell
real high frequencies from a block seam or unstructured sharpening noise.
None of these networks or operations are part of exported inference.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as sn


def scale64(x):
    if x.size(-1) == 64:
        return x
    return F.avg_pool2d(x, 2).contiguous(memory_format=torch.channels_last)


def crop(x, size=40):
    # Sample integer-aligned windows. Resampling blur would hide precisely
    # the sharpness and aliasing which the local critic is meant to judge.
    n, _, h, w = x.shape
    assert h == w and h >= size
    dev = x.device
    width = h - size + 1
    pos = torch.randint(width, (n, 2), device=dev)
    near = torch.randint(max(1, width//2), (n, 2), device=dev)
    near += width//4
    pos = torch.where(torch.rand(n, 1, device=dev) < 0.56, near, pos)
    off = torch.arange(size, device=dev)
    rows = pos[:, 0, None, None] + off[None, :, None]
    cols = pos[:, 1, None, None] + off[None, None, :]
    idx = torch.arange(n, device=dev)[:, None, None]
    a = x.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)
    return a.contiguous(memory_format=torch.channels_last)


class DetailCritic(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        width = 3
        for i, size in enumerate((32, 48, 80, 112)):
            if i == 0:
                blocks += [sn(nn.Conv2d(width, size, 3, padding=1)), nn.LeakyReLU(0.2)]
                width = size
            blocks += [sn(nn.Conv2d(width, size, 4, stride=2, padding=1)), nn.LeakyReLU(0.2)]
            width = size
        self.layers = nn.Sequential(*blocks, nn.Flatten(), sn(nn.Linear(width*4, 1)))

    def forward(self, x):
        return self.layers(crop(x)).flatten()

    def loss(self, prior, real):
        a, b = self(torch.cat((real, prior.detach()))).chunk(2)
        return F.relu(1-a).mean() + F.relu(1+b).mean()


def lattice(a, b, period):
    """Match teacher edge statistics at all subpixel phases in both axes.

    A seam at the block boundary or a single bright pixel in every cell
    should be visible even if the mean of all the gradients matches.
    """
    def moments(t):
        d = t.float()
        def axis(x):
            v = (x[..., period:] - x[..., period-1:-1]).abs()
            v = v.unflatten(-1, (-1, period)).mean((0, 2, 3))
            return v - v.mean(1, keepdim=True)
        return torch.cat([axis(d), axis(d.transpose(2, 3))], 0)
    return F.l1_loss(moments(a), moments(b))


def local_edges(fake, real):
    """Match first- and second-order contrast without rewarding white noise."""
    def stats(t):
        x = t.float()
        gray = x[:,0:1]*0.299 + x[:,1:2]*0.587 + x[:,2:3]*0.114
        x = torch.cat((gray, x[:,0:1]-gray, x[:,2:3]-gray), 1)
        left = x[:, :, 1:-1, :-2]
        top = x[:, :, :-2, 1:-1]
        right = x[:, :, 1:-1, 2:]
        bottom = x[:, :, 2:, 1:-1]
        c = x[:, :, 1:-1, 1:-1]
        gradient = (right-left).abs() + (bottom-top).abs()
        laplace = (left + right + top + bottom - 4*c).abs()
        # Local contrast, including stronger responses and large smooth areas.
        feat = torch.cat((gradient, gradient.square(), laplace), 1)
        k = x.size(-1)//128
        center = feat[:, :, 36*k:88*k, 32*k:96*k]
        return torch.cat((feat.mean((0,2,3)), center.mean((0,2,3))))
    return F.l1_loss(stats(fake), stats(real))
