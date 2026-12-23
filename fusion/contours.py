"""Training-only shape and stroke statistics.

A mean edge score can be matched with isolated high contrast speckles.
Match the distributions of directional and isotropic contrast separately,
including transitions in the dark, flat areas of a picture. Gradients of
this loss do not ask a new sample to copy a specific kitten's outline.
"""
import torch
from torch.nn import functional as F


def grouped_distance(x):
    # Sort over the batch and the spatial sites, leaving channels separate.
    # Log compression gives low-energy regions a usable training signal.
    a, b = x.chunk(2)
    def order(t):
        return t.transpose(0, 1).flatten(1).sort(1).values
    return (order(a) - order(b)).abs().mean()


def contrast(y, window):
    # Structure tensor of the Sobel responses. Trace and eigenvalue gap
    # distinguish a long clean edge from unstructured contrast.
    h = y[:, :, :, 2:] - y[:, :, :, :-2]
    v = y[:, :, 2:, :] - y[:, :, :-2, :]
    u = (h[:, :, :-2] + 2*h[:, :, 1:-1] + h[:, :, 2:]) * .25
    v = (v[:, :, :, :-2] + 2*v[:, :, :, 1:-1] + v[:, :, :, 2:]) * .25
    energy = torch.cat((u.square(), v.square(), u*v), 1)
    xx, yy, xy = F.avg_pool2d(energy, window, 3).chunk(3, 1)
    total = xx + yy
    gap = ((xx-yy).square() + 4*xy.square() + 1.e-10).sqrt()
    features = torch.cat((total, total + gap, (total-gap).clamp_min(0)), 1)
    return (features + 0.0008).log() * .5


def response(rgb):
    y = rgb[:, :1]*.299 + rgb[:, 1:2]*.587 + rgb[:, 2:3]*.114
    differences = torch.cat((y, rgb[:, :1]-y, rgb[:, 2:]-y), 1)
    # Signed difference at adjacent pixels, then compare the residual
    # perpendicular to it. This exposes incoherent fine scale deviations.
    d = differences[:, :, 1:] - differences[:, :, :-1]
    residual = d[:, :, :, 1:] - d[:, :, :, :-1]
    fine = F.avg_pool2d(residual.abs(), 5, 3)
    return y, (fine + .005).log()


def contour_loss(fake, real):
    with torch.autocast(device_type=real.device.type, enabled=False):
        x = torch.cat((fake, real)).float()
        y, fine = response(x)
        return (.58 * grouped_distance(contrast(y, 5))
                + .22 * grouped_distance(contrast(F.avg_pool2d(y, 2), 5))
                + .2 * grouped_distance(fine))


def pair_distance(fake, real):
    """Variation of image structure for two draws of an identical query.

    Compare pair distances *after* pooling. A white-noise perturbation is
    a poor substitute for changing a silhouette. The two items in a real
    pair and the two generator draws may appear in either order.
    """
    def features(x):
        x = F.avg_pool2d(x.float(), 4)
        y = x[:, :1]*.299 + x[:, 1:2]*.587 + x[:, 2:]*.114
        eyes = y[:, :, 7:24, 6:26]
        gx = eyes[:, :, 1:-1, 2:] - eyes[:, :, 1:-1, :-2]
        gy = eyes[:, :, 2:, 1:-1] - eyes[:, :, :-2, 1:-1]
        gradients = torch.cat((gx,gy), 1)
        a, b = gradients.flatten(1).chunk(2)
        angle = 1 - F.cosine_similarity(a,b,dim=1,eps=1.e-5)
        def distance(value):
            a, b = value.chunk(2)
            return (a-b).abs().mean((1,2,3))
        return torch.stack((2*distance(x),2*distance(eyes),distance(gradients),angle),1)

    a, b = features(fake), features(real)
    # Match the overall distribution as well as the sample-wise scale.
    return .8*grouped_distance(torch.cat((a,b))) + .2*F.l1_loss(a,b)
