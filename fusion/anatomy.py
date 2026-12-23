"""Training-only density of local, pose-conditioned facial contrast.

The predictor sees many correct eye pairs and muzzles at different scales.
A soft neighbourhood in contrast space scores whether BOTH eyes make sense
together. In particular, a good left pupil and a good right pupil from two
incompatible views need not form a plausible pair.

No exemplar, training index, descriptor or fitted distribution goes into a
checkpoint or the TVM model. Input/output of the generator remain unchanged.
"""
import math
import torch
from torch.nn import functional as F

from data import label_view
from face import axes, gray, normalized_faces, stable_positions


def regions(t):
    """Two joint measurements in an eye-relative coordinate frame."""
    assert t.shape[1:] == (3, 64, 64)
    light = gray(t.float())
    avg = F.avg_pool2d(light, 13, 1, 6, count_include_pad=False)
    deviation = light - avg
    sq = F.avg_pool2d(deviation.square(), 13, 1, 6, count_include_pad=False)
    x = deviation * torch.rsqrt(sq + .0144)
    # Integrate before subsampling to reduce sensitivity to phase, especially
    # when two tiny highlights are roughly one pixel wide in the source.
    coarse = F.avg_pool2d(x, 4, 2, 1)
    fine = F.avg_pool2d(x, 2) - coarse
    def window(a, b, c, d):
        def unit(v):
            v = v[:, :, a:b, c:d].flatten(1)
            return F.normalize(v, dim=1, eps=.04 * math.sqrt(v.size(1)))
        return torch.cat((unit(coarse) * math.sqrt(.85), unit(fine) * math.sqrt(.15)), 1)
    # Includes the bridge for the eyes, both whisker pads for the nose.
    return window(6, 19, 1, 31), window(14, 28, 5, 27)


def groups(y):
    # Normalize right profiles to left before feature extraction. Attire,
    # background, seed and identity are not used to retrieve samples.
    view = y[:, 3]
    profile = (view == 1) | (view == 2)
    angle = profile.long() + 2 * (view == 4).long()
    return torch.stack((angle, (y[:, 1] == 2).long(), y[:, 5], (y[:, 0] == 1).long()), 1)


def oriented(t, y):
    return torch.where((y[:, 3] == 2)[:, None, None, None], t.flip(3), t)


def log_density(similarity, tau=.022):
    # A normalized mixture with equal weights. Subtracting the group size
    # keeps diagnostics comparable across classes of different frequency.
    count = torch.isfinite(similarity).sum(1).clamp_min(1)
    return (1 + tau * (count.log() - torch.logsumexp(similarity / tau, 1)))


class ContrastPrior:
    def __init__(self, labels, vectors):
        self.labels = labels
        self.vectors = tuple(v.T.contiguous().detach() for v in vectors)
        # Exclude impossible contexts structurally. Other class differences
        # carry a soft penalty. Reflections can vary between styles and coats.
        self.counts = torch.bincount(labels[:, 0] * 2 + labels[:, 1], minlength=6)
        assert self.counts.numel() == 6 and int(self.counts.min()) > 0

    @classmethod
    @torch.no_grad()
    def fit(cls, data, locator):
        photos, labels, views = data[:3]
        summaries = []
        tags = []
        reliable = []
        for rgb, words, v in zip(photos.split(64), labels.split(64), views.split(64)):
            x = rgb.float() / 127.5 - 1
            if x.size(-1) == 256:
                x = F.avg_pool2d(x, 2)
            p, conf, drift = stable_positions(locator, x)
            _, length, _ = axes(p)
            valid = ((conf.amin(1) > .75) & (drift.amax(1) < 2.8) &
                     (length > 15) & (length < 46) & (p[:, 1, 0] - p[:, 0, 0] > 14))
            crop = normalized_faces(x, p)
            # A reflected profile would simply duplicate the same observation.
            for flip in (False, True):
                view = label_view(v, torch.full_like(v, flip))
                y = torch.cat((words[:, :3], view[:, None], words[:, 3:]), 1)
                tags.append(groups(y))
                summaries.append(regions(crop.flip(3) if flip else crop))
                reliable.append(valid & (v != 1) if flip else valid)
        keep = torch.cat(reliable)
        vectors = [torch.cat(part)[keep] for part in zip(*summaries)]
        if photos.is_cuda:
            vectors = [part.half() for part in vectors]
        return cls(torch.cat(tags)[keep], vectors)

    def score(self, t, y):
        with torch.autocast(device_type=t.device.type, enabled=False):
            query = groups(y)
            different = query[:, None] != self.labels[None, :]
            hard = different[:, :, :2].any(2)
            penalty = .064 * different[:, :, 2] + .047 * different[:, :, 3]
            parts = []
            for a, b in zip(regions(oriented(t, y)), self.vectors):
                sim = (a.to(b.dtype) @ b).float() - penalty
                parts.append(log_density(sim.masked_fill(hard, -torch.inf)))
            return torch.stack(parts, 1)

    def loss(self, measured, y):
        _, reliable, aligned = measured
        img = aligned[:len(y)]
        cost = self.score(img, y)
        # Give extra weight to the long tail instead of pulling every
        # near-perfect face towards the mode of the distribution.
        weights = reliable[:len(y)].float()
        low = cost.detach().new_tensor([.28, .38])
        emphasis = 1 + .9 * ((cost.detach() - low) / .32).clamp(0, 1)
        weight = weights[:, None] * emphasis
        total = (cost * weight).sum(0) / weight.sum(0).clamp_min(1)
        return .58 * total[0] + .42 * total[1]
