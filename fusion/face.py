"""Measure the face in an eye-relative frame. Used only during development.

A rigid in-plane rotation or a change in scale leaves all three normalized
nose coordinates unchanged. The generator never receives a crop, landmark,
mask, or reference image as input. Real profiles do not need mirror symmetry.
"""
import torch
from torch.nn import functional as F


def axes(points):
    center = points[:, :2].mean(1)
    delta = points[:, 1] - points[:, 0]
    distance = delta.norm(dim=1).clamp_min(1.e-4)
    x = delta / distance[:, None]
    y = torch.stack((-x[:, 1], x[:, 0]), 1)
    return center, distance, torch.stack((x, y), 1)


def geometry(points):
    center, distance, basis = axes(points)
    displacement = torch.stack((points[:, 2] - center, points[:, 3] - points[:, 2]), 1)
    normalized = displacement @ basis.transpose(1, 2) / distance[:, None, None]
    return normalized.flatten(1)


def normalized_faces(images, points, side=64, jitter=None):
    """Take a single similarity crop of both eyes, nose, cheeks and mouth.

    Centers and scale are detached so a critic cannot be fooled by moving
    the sampling window. The nose and mouth participate only as pixels.
    """
    center, width, basis = axes(points.detach())
    width = width.clamp(18., 44.)
    u = (torch.arange(side, device=images.device, dtype=torch.float) + .5) * (2 / side) - 1
    y, x = torch.meshgrid(u, u, indexing="ij")
    field = torch.stack((x, y + .19), 2).reshape(1, -1, 2)
    if jitter is not None:
        field = field * (1 + jitter[:, None, 2:]) + jitter[:, None, :2]
    coord = center[:, None, :] + width[:, None, None] * (field @ basis)
    grid = (coord.reshape(len(width), side, side, 2) - 63.5) / 64
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)


def gray(x):
    return x[:, :1] * .299 + x[:, 1:2] * .587 + x[:, 2:] * .114


def symmetry(faces):
    """Scale-insensitive differences on opposite sides of the eye line."""
    assert faces.shape[-2:] == (64, 64)
    y = gray(faces)
    x = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)
    residual = (x - x.flip(3)).abs()
    eye = residual[:, :, 15:36, 5:27].mean((1, 2, 3))
    muzzle = residual[:, :, 32:52, 18:32].mean((1, 2, 3))
    return torch.stack((eye, muzzle), 1)


def binocular_stats(faces):
    y = gray(faces)[:, 0, 16:36, :]
    pair = torch.stack((y[:, :, 6:26], y[:, :, 38:58].flip(2)), 1)
    x = F.avg_pool2d(pair, 3, 1)
    v = x - x.mean((2, 3), keepdim=True)
    # Joint contrast and shape. Two almost featureless patches should
    # never be considered a matching pair of sharply drawn eyes.
    contrast = v.square().mean((2, 3)).clamp_min(1.e-6).sqrt()
    balance = contrast.amin(1) / contrast.amax(1).clamp_min(.12)
    correlation = F.cosine_similarity(v[:, 0].flatten(1), v[:, 1].flatten(1), eps=1.e-6)
    return balance, correlation


def stable_positions(locator, x):
    # Two estimates, including the same face after horizontal reflection.
    coords, conf = locator.locate(torch.cat((x, x.flip(3))))
    a, b = coords.chunk(2)
    c, d = conf.chunk(2)
    order = (1, 0, 2, 3)
    b = b[:, order] * b.new_tensor((-1., 1.)) + b.new_tensor((127., 0.))
    both = torch.minimum(c, d[:, order])
    drift = (a-b).norm(dim=2)
    return (a+b) * .5, both, drift
