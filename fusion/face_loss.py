"""Supervise joint facial anatomy during training only.

The complete face is judged in a frame defined by the eye line. Both
profile views keep their natural perspective. Neither a post-processing
pass nor a landmark predictor is used at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as sn

from face import axes, binocular_stats, geometry, gray, normalized_faces, symmetry


class PortraitCritic(nn.Module):
    """Judge both eyes, the bridge and the muzzle in one receptive field."""

    def __init__(self):
        super().__init__()
        blocks = []
        d = 5
        for i, width in enumerate((32, 48, 80, 96)):
            if i == 0:
                blocks.extend((sn(nn.Conv2d(d, width, 3, padding=1)), nn.LeakyReLU(.2)))
                d = width
            blocks.extend((sn(nn.Conv2d(d, width, 4, stride=2, padding=1)), nn.LeakyReLU(.2)))
            d = width
        self.main = nn.Sequential(*blocks, nn.Flatten(), sn(nn.Linear(96 * 16, 1)))
        self.center = nn.Sequential(
            sn(nn.Conv2d(5, 32, 3, padding=1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(32, 48, 4, stride=2, padding=1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(48, 64, 4, stride=2, padding=1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(64, 96, 4, stride=2, padding=1)), nn.LeakyReLU(.2),
            nn.Flatten(), sn(nn.Linear(96 * 16, 1)))

    def forward(self, x):
        y = gray(x)
        pair = torch.cat((x, y.flip(3), y - y.flip(3)), 1)
        pair = pair.contiguous(memory_format=torch.channels_last)
        return torch.cat((self.main(pair), self.center(pair[:, :, 25:57, 16:48])), 1)

    def loss(self, real, proposed):
        # Both crops are views of one concatenated grid_sample output.
        # Detach the real view too, leaving that graph for the generator.
        a, b = self(torch.cat((real.detach(), proposed.detach()))).chunk(2)
        return F.relu(1 - a).mean() + F.relu(1 + b).mean()


def portrait_pairs(locator, fake, real):
    with torch.autocast(device_type=fake.device.type, enabled=False):
        n = len(fake)
        img = torch.cat((fake, real)).float()
        # Pass coordinate gradients through a lowpass to avoid a solution
        # that merely perturbs one bright pixel inside the landmark window.
        coarse = F.avg_pool2d(img, 5, 1, 2, count_include_pad=False)
        coords, confidence = locator.locate(coarse + (img - coarse).detach())
        _, distance, _ = axes(coords)
        reliable = ((confidence.amin(1) > .65) & (distance > 15) & (distance < 46)
                    & ((coords[:, 1, 0] - coords[:, 0, 0]) > 14))
        aligned = normalized_faces(img, coords)
        jitter = torch.rand(n, 3, device=img.device) - .5
        jitter = jitter * jitter.new_tensor((.11, .11, .13))
        crops = normalized_faces(img, coords, jitter=jitter.repeat(2, 1))
        return (*crops.chunk(2), (coords, reliable, aligned))


def proportions(measured, labels):
    """Only penalize excess asymmetry. Keep natural pupil size and gaze."""
    coords, reliable, aligned = measured
    with torch.autocast(device_type=coords.device.type, enabled=False):
        uv = geometry(coords)
        balance, correlation = binocular_stats(aligned)
        residual = symmetry(aligned)
        a, b = uv.chunk(2)
        view = labels[:, 3]
        valid = reliable.reshape(2, -1).all(0).to(coords.dtype).detach()
        front = ((view == 0) | (view == 4)).float()
        tilted = (view == 3).float()
        center = front + .65 * tilted
        # Offsets are fractions of eye separation. Compare aspect ratios
        # rather than setting absolute locations in image coordinates.
        bound = b.new_tensor((.34, .82, .16, .42))
        baseline = torch.maximum(b.abs(), b.new_tensor((.035, .12, .024, .06)))
        margin = (baseline + b.new_tensor((.011, .07, .016, .055))).minimum(bound)
        axial = F.relu(a.abs() - margin)
        align = (4.5 * axial[:, 0] * center + 2 * axial[:, 1] +
                 3.5 * axial[:, 2] + 1.8 * axial[:, 3] +
                 3. * F.relu(.11 - a[:, 1]) + 3. * F.relu(.057 - a[:, 3]))
        # Leave room for illumination differences and off-axis gaze. The
        # two teacher samples are drawn independently for each description.
        eyes, target = balance.chunk(2)
        corr, other = correlation.chunk(2)
        pred, expected = residual.chunk(2)
        excess = F.relu(pred - expected - .015)
        shape = (1.25 * F.relu(target - eyes - .035) +
                 (.25 + center) * (.38 * F.relu(other - corr - .06) +
                                   .9 * excess[:, 0] + 1.5 * excess[:, 1]))
        return ((shape + align) * valid).sum() / valid.sum().clamp_min(1.)


def preserve(images, reference, points):
    # Constrain the background and silhouette without using a fixed
    # rectangular mask that could burn a visible edge into the output.
    center, distance, _ = axes(points.detach())
    r = torch.arange(128, device=images.device)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    radius = distance[:, None, None].clamp(20, 44)
    dx = (xx - center[:, 0, None, None]) / radius
    dy = (yy - center[:, 1, None, None]) / radius - .20
    weight = torch.sigmoid((dx.square() + 1.25 * dy.square() - .95) * 5.)
    return ((images.float() - reference.float()).abs() * weight[:, None]).mean()


def structure(measured):
    """Supervise placement of dark lines and highlights in the same view.

    Only compare coarse normalized contrast. Identity-specific texture
    and high-frequency details remain unconstrained by this loss.
    """
    _, reliable, faces = measured
    with torch.autocast(device_type=faces.device.type, enabled=False):
        y = gray(faces.float())
        low = F.avg_pool2d(y, 4, 2, 1)
        # Local normalization keeps a black muzzle and the edge of a
        # white muzzle visible at very different absolute intensities.
        centered = low - F.avg_pool2d(low, 9, 1, 4, count_include_pad=False)
        scale = F.avg_pool2d(centered.square(), 9, 1, 4, count_include_pad=False)
        v = centered * torch.rsqrt(scale + .012)
        pred, target = v.chunk(2)
        mask = reliable.reshape(2, -1).all(0).float().detach()
        def reduce(t):
            v = t.abs().mean((1, 2, 3))
            return (v * mask).sum() / mask.sum().clamp_min(1.)
        diff = pred - target
        return (.46 * reduce(diff[:, :, 8:18, 3:29]) +
                .54 * reduce(diff[:, :, 14:26, 10:22]))


def change_scene(y):
    """Draw another training background without drawing a held-out pair."""
    avoid = (3 * y[:, 1] + 2) % 8
    # Rank on the seven-element training ring, then move by 1..6.
    rank = (y[:, 2] - avoid - 1) % 8
    step = torch.randint(1, 7, rank.shape, device=y.device)
    changed = y.clone()
    changed[:, 2] = (avoid + 1 + (rank + step) % 7) % 8
    return changed


def consistency(first, other, coords):
    """Changing the background should not move one eye or bend a nose.

    Sample the two faces in the *same* frame. Comparing gradients rather
    than absolute colors preserves different kinds of illumination.
    """
    with torch.autocast(device_type=first.device.type, enabled=False):
        x = torch.cat((first.float(), other.float()))
        y = gray(normalized_faces(x, coords.repeat(2, 1, 1)))[:, :, 12:52, 5:59]
        x = F.avg_pool2d(y, 3, 1)
        dx = x[:, :, 1:-1, 2:] - x[:, :, 1:-1, :-2]
        dy = x[:, :, 2:, 1:-1] - x[:, :, :-2, 1:-1]
        a, b = torch.cat((dx, dy), 1).flatten(1).chunk(2)
        return 1 - F.cosine_similarity(a, b, dim=1, eps=1.e-5).mean()
