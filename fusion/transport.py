"""Training-only matching of independent latent draws and observed motion.

A pair of training examples shares all six words. Find the best assignment
of an independent batch of latent pairs, allowing each pair to be flipped.
Importantly, we only permute whole noise vectors. We neither memorize a
per-image latent nor change the sampling distribution at deployment.
"""
import torch
from torch.nn import functional as F

from axes import measure, pairwise


def assignment(observed, proposed, valid):
    from scipy.optimize import linear_sum_assignment

    assert len(observed) == len(proposed) == len(valid)
    # The two orders have equal norms. Choose the sign of the dot product.
    a, b = (t.clamp(-3, 3) for t in (observed, proposed))
    covariance = a @ b.T
    distance = a.square().sum(1, keepdim=True) + b.square().sum(1) - 2 * covariance.abs()
    cost = torch.where(valid[:, None], distance, 0)
    _, indices = linear_sum_assignment(cost.cpu().numpy())
    j = torch.as_tensor(indices, device=a.device)
    invert = valid & (covariance.gather(1, j[:, None]).flatten() < 0)
    k = j + len(j)
    return torch.cat((torch.where(invert, k, j), torch.where(invert, j, k)))


@torch.no_grad()
def match(locator, real, noise, basis):
    axes, scale = basis
    coords, good = measure(locator, real.float())
    valid = good.reshape(2, -1).all(0)
    observed = pairwise(coords) / scale
    proposed = pairwise(noise) @ axes
    return noise[assignment(observed, proposed, valid)]


def response(x):
    # Bandpass features at the scale of heads and ears. Matching one
    # pair's *difference*, not individual pixel positions, preserves
    # latitude in the placement of the two portraits.
    x = F.avg_pool2d(x[:, :, 14:114, 14:114].float(), 4)
    y = x[:, :1] * .299 + x[:, 1:2] * .587 + x[:, 2:] * .114
    low = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)
    high = y - low
    variance = F.avg_pool2d(high.square(), 5, 1, 2, count_include_pad=False)
    norm = high * torch.rsqrt(.0225 + variance)
    a = F.avg_pool2d(norm, 3, 1, 1, count_include_pad=False)
    return torch.cat((a, norm * .4), 1)


def matching_loss(generated, reference):
    with torch.autocast(device_type=generated.device.type, enabled=False):
        a, b = [pairwise(response(t)).flatten(1) for t in (generated, reference)]
        # Bound the effects of nearly identical samples.
        units = (a.size(1) ** .5)
        x, y = a.norm(dim=1) / units, b.norm(dim=1) / units
        angle = 1 - F.cosine_similarity(a, b, dim=1, eps=.03 * units)
        return (angle * (b.norm(dim=1) / (.18 * units)).clamp_max(1)).mean() + \
            .35 * F.smooth_l1_loss(x, y, beta=.09)
