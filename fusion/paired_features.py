"""Perceptual losses on two independent samples sharing all six attributes.

The two images of a pair are an unordered set. A paired camera crop and
a single assignment across all DINO layers avoid penalizing the network
for drawing the two subjects in either order. The energy score also
measures the differences *between* images, including features that do
not coincide with movement of the eyes.
"""

import torch
import torch.nn.functional as F


def differences(layers):
    return [(u - v).abs() for u, v in (x.chunk(2) for x in layers)]


def distance(a, b):
    # Class and local tokens contribute independently of the crop size.
    d = ((a - b).square().sum(2) + 1e-6).sqrt()
    return 0.37 * d[:, 0] + 0.63 * d[:, 1:].mean(1)


def paired(real, fake):
    costs = []
    orientation = []
    with torch.autocast(device_type=real[0].device.type, enabled=False):
        for original, generated in zip(real, fake):
            a, b = F.normalize(original.float(), dim=2).chunk(2)
            u, v = F.normalize(generated.float(), dim=2).chunk(2)
            direct = distance(a, u) + distance(b, v)
            swapped = distance(a, v) + distance(b, u)
            orientation.append((swapped - direct).detach())
            expected = distance(a, b)
            actual = distance(u, v)
            # A two-draw energy score. Each off-diagonal term represents
            # a pair of conditionally independent samples. This estimate
            # can be negative. Match the distribution of distances too.
            score = 0.25 * (direct + swapped) - 0.5 * (expected + actual)
            spread = F.smooth_l1_loss(
                actual.sort().values, expected.sort().values, beta=0.08
            )
            costs.append(score.mean() + 0.24 * spread)
    order = (torch.stack(orientation).sum(0) >= 0)[:, None, None]

    def align(t):
        a, b = t.chunk(2)
        return torch.cat((torch.where(order, a, b), torch.where(order, b, a)))

    return [align(x) for x in real], torch.stack(costs).mean()
