"""Learn directions of variation from pairs with the same description.

No target coordinate is specified by hand. An orthogonal regression on
the previous generator identifies latent directions that already affect
geometry. A separate sample of matched training pairs supplies the scale
of those variations. No post-process or geometric transform at inference.
"""

import torch
import torch.nn.functional as F
from network import noise_lut, NOISE_ZERO, NOISE_SCALE
from pairs import draw_pairs


def measure(locator, images):
    xy, conf = locator.locate(images)
    delta = xy[:, 1] - xy[:, 0]
    quality = (
        (conf.amin(1) > 0.65)
        & (delta[:, 0] > 14)
        & (delta[:, 0] < 48)
        & (delta[:, 1].abs() < 16)
    )
    return torch.cat((xy.mean(1), delta), 1), quality


def pairwise(v):
    a, b = v.chunk(2)
    return a - b


@torch.no_grad()
def learn(reference, locator, training, neighbors):
    dev = training[0].device
    dim = reference.shape.z
    assert reference.shape.size == 128 and dim >= 4
    lut = (noise_lut().to(dev).float() - NOISE_ZERO) / NOISE_SCALE
    observed, draws, coords = [], [], []
    devices = [] if dev.type == "cpu" else [dev]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(14232)
        if dev.type == "cuda":
            torch.cuda.manual_seed(14232)
        for _ in range(32):
            images, y = draw_pairs(training, neighbors, 64)
            if images.size(-1) == 256:
                images = F.avg_pool2d(images, 2)
            noise = lut[torch.randint(256, (len(y), dim), device=dev)]
            x = reference(noise, y)
            a, good = measure(locator, x)
            b, valid = measure(locator, images)
            keep = (good & valid).view(2, -1).all(0)
            observed.append(pairwise(b)[keep])
            coords.append(pairwise(a)[keep])
            draws.append(pairwise(noise)[keep])
    z = torch.cat(draws).cpu().double()
    q = torch.cat(coords).cpu().double()
    data = torch.cat(observed).cpu().double()
    assert len(z) >= 800
    # Robust scale in displacement per unit change in independent noise.
    clipped = torch.minimum(data.abs(), data.abs().quantile(0.95, dim=0))
    scale = (clipped.square().mean(0) * 0.5).sqrt().clamp_min(0.5)
    norm = (q.square().mean(0) * 0.5).sqrt().clamp_min(0.25)
    u, _, vt = torch.linalg.svd(z.T @ (q / norm), full_matrices=False)
    axes = u @ vt
    torch.testing.assert_close(axes.T @ axes, torch.eye(4, dtype=torch.float64))
    print(
        "calibrated",
        len(z),
        "pairs",
        norm.tolist(),
        "target scale",
        scale.tolist(),
        flush=True,
    )
    return axes.to(device=dev, dtype=torch.float32), scale.to(
        device=dev, dtype=torch.float32
    )


def displacement(locator, noise, images, fit):
    with torch.autocast(device_type=images.device.type, enabled=False):
        axes, scale = fit
        t = images.float()
        smoothed = F.avg_pool2d(t, 5, 1, 2, count_include_pad=False)
        v = smoothed + (t - smoothed).detach()
        x, good = measure(locator, torch.cat((v, v.flip(3))))
        target = pairwise(noise.float()) @ axes
        target = 2 * torch.tanh(0.41 * target)
        direct, mirror = x.chunk(2)
        flip = target.new_tensor((-1, 1, 1, -1))
        # Consistency under reflection constrains the displacement of a
        # genuine eye. One isolated high-contrast pixel cannot supply it.
        a = pairwise(direct) / scale
        b = pairwise(mirror) * flip / scale

        def penalty(x):
            return F.smooth_l1_loss(x, target, reduction="none", beta=0.55).mean(1)

        visible = good.float().reshape(2, 2, -1).prod(1)
        return ((penalty(a) * visible[0] + penalty(b) * visible[1]) * 0.5).mean()
