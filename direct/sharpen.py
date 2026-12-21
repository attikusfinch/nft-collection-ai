"""Adversarial fine tuning at full resolution with randomly aligned, center-biased crops."""

from model import ROOT, D, t, nn, Generator, training_data, group
from learn import show, smooth
from network import noise
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import time
import copy
import sys


class Patches(nn.Module):
    def __init__(self):
        super().__init__()
        parts = []
        prev = 1
        for width in (32, 48, 80, 128):
            parts.extend(
                [spectral_norm(nn.Conv2d(prev, width, 4, 2, 1)), nn.LeakyReLU(0.2)]
            )
            prev = width
        self.net = nn.Sequential(*parts, spectral_norm(nn.Conv2d(prev, 1, 3, 1, 1)))

    def forward(self, x):
        # Sample at native resolution. Vary the origin so the critic cannot rely on block phase.
        n = len(x)
        center = (t.randn(n, 2, device=D) * 18 + 32).long().clamp(0, 64)
        r = t.arange(64, device=D)
        i, j = center[:, :, None, None].unbind(1)
        crop = x[t.arange(n, device=D)[:, None, None], i + r[:, None], j + r]
        return self.net(crop[:, None] * 2 - 1)


def phase_loss(v):
    # Within each image match the mean slope of all eight phases, separately by axis.
    s = v.diff(dim=2).abs().mean(1)[:, :120].reshape(-1, 15, 8).mean(1)
    return (s - s.mean(1, keepdim=True)).abs().mean()


def run(steps):
    t.manual_seed(451)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    x, c, _, _ = training_data()
    x = x * 0.5 + 0.5
    p = 1 / t.bincount(c)[c]
    prob = t.stack([p * (group(c) == i) for i in range(4)])
    order = (
        t.multinomial(prob, steps * 12, replacement=True)
        .view(4, steps, 12)
        .transpose(0, 1)
        .reshape(steps, 48)
    )
    net = Generator()
    net.load_state_dict(t.load(ROOT / "pixels.pt", weights_only=True))
    teacher = copy.deepcopy(net).requires_grad_(False)
    avg = copy.deepcopy(net)
    # Retain layout and the latent map.
    net.layers[:3].requires_grad_(False)
    net.emb.requires_grad_(False)
    critic = Patches().to(D)
    optim = t.optim.Adam(
        net.layers[3:].parameters(), lr=0.000095, betas=(0.5, 0.99), fused=True
    )
    disc = t.optim.Adam(critic.parameters(), lr=0.00023, betas=(0.0, 0.99), fused=True)
    fixed = t.tensor(
        [s * 3 + j % 3 for s in (3, 4, 6, 7, 13, 14, 18, 20) for j in range(8)],
        device=D,
    )
    z0 = noise(len(fixed))
    start = time.time()
    for it in range(steps):
        idx = order[it]
        z = noise(48)
        src = teacher(z, c[idx])
        result = net(z, c[idx])
        real = x[idx]
        if it % 2:
            real = real.flip(2)
        critic.requires_grad_(True)
        a, b = critic(t.cat([real, result.detach()])).chunk(2)
        dl = F.relu(1 - a).mean() + F.relu(1 + b).mean()
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        critic.requires_grad_(False)
        value = critic(result)
        target = src + 0.38 * (src - smooth(src, 5))
        err = (target - result).abs()
        edge = (src - smooth(src, 9)).abs()
        loss = (err * (1 + 5 * edge)).mean() + 0.9 * (
            smooth(result - src, 7)
        ).abs().mean()
        loss += 1.8 * (phase_loss(result) + phase_loss(result.transpose(1, 2)))
        loss -= 0.032 * value.mean()
        optim.param_groups[0]["lr"] = 0.00013 * (1 - 0.7 * it / steps)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.02)
            if (it + 1) % 400 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(loss),
                    float(err.mean()),
                    float(dl),
                    flush=True,
                )
                show(
                    [teacher(z0, fixed)[::2], avg(z0, fixed)[::2]],
                    "stepS" + str(it + 1) + ".png",
                )
                t.save(avg.state_dict(), ROOT / "sharp.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2400)
