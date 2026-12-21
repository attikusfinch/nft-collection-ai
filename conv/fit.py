"""Train with paired reconstructions, an image discriminator and independent latent draws."""

import copy
import sys
import time
from PIL import Image
from torch.nn.utils import spectral_norm
import torch.nn.functional as F
from network import ROOT, Generator, D, t, nn, base, noise, decode, dataset, levels


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 48, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(48, 96, 4, 2, 1),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.2),
            nn.Conv2d(96, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(2048, 32),
            nn.BatchNorm1d(32, affine=False),
        )

    def forward(self, x):
        return self.layers(x.permute(0, 3, 1, 2) * 2 - 1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            spectral_norm(nn.Conv2d(4, 48, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(48, 96, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(96, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            spectral_norm(nn.Linear(2048, 256)),
            nn.LeakyReLU(0.2),
        )
        self.real = spectral_norm(nn.Linear(256, 1))
        self.cls = spectral_norm(nn.Linear(256, 21))
        self.cond = nn.Embedding(21, 256)

    def forward(self, x, c):
        x = (x.permute(0, 3, 1, 2) - 0.5) * 3
        n = len(x)
        s = t.rand(n, 4, device=D)
        u = s[:, 0] * 0.18 + 0.91
        a = t.stack(
            (u, u * 0, (s[:, 1] - 0.5) * 0.16, u * 0, u, (s[:, 2] - 0.5) * 0.16), 1
        ).reshape(-1, 2, 3)
        x = F.grid_sample(
            x,
            F.affine_grid(a, x.size(), align_corners=False),
            padding_mode="reflection",
            align_corners=False,
        )
        h = self.layers(x + (s[:, 3, None, None, None] - 0.5) * 0.08)
        return self.real(h).flatten() + (self.cond(c // 3) * h).sum(1) / 16, self.cls(h)


@t.no_grad()
def prepare():
    raw, c, _, _ = dataset()
    codec = base.Codec().to(D)
    codec.load_state_dict(t.load("codec.pt", weights_only=True))
    x = t.cat((raw, raw.flip(2)))
    y = t.cat([codec.encode(base.tiles(b)) for b in x.split(64)]).view(-1, 32, 32, 4)
    return (y * levels).round() / levels, c.repeat(2)


@t.no_grad()
def sample(net, z, c, name):
    x = decode(net(z, c, 1))
    y = x.reshape(-1, 8, 128, 128).transpose(1, 2).reshape(-1, 1024)
    Image.fromarray(y.byte().cpu().numpy()).save(ROOT / (name + ".png"))


def run(steps):
    t.manual_seed(487)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    real, cond = prepare()
    g = Generator()
    e = Encoder().to(D)
    d = Critic().to(D)
    avg = copy.deepcopy(g)
    opt = t.optim.Adam(
        list(g.parameters()) + list(e.parameters()),
        lr=0.001,
        betas=(0.5, 0.99),
        fused=True,
    )
    disc = t.optim.Adam(d.parameters(), lr=0.00025, betas=(0.0, 0.99), fused=True)
    c0 = t.tensor(
        [s * 3 + k % 3 for s in (6, 3, 13, 18, 14, 4) for k in range(8)], device=D
    )
    z0 = noise(len(c0))
    w = t.tensor([1, 0.24, 0.24, 0.11], device=D)
    tic = time.time()
    n = 64
    for it in range(1, steps + 1):
        q = min(1, max(0, (it / steps - 0.36) / 0.45))
        adv = min(1, max(0, (it - 400) / 1400))
        opt.param_groups[0]["lr"] = (
            0.00085 * (1 - 0.65 * adv) * (1 - 0.75 * max(0, (it / steps - 0.78) / 0.22))
        )
        idx = t.randint(len(real), (n,), device=D)
        y = real[idx]
        c = cond[idx]
        h = e(y)
        z = (0.5 + (h + 0.12 * t.randn_like(h)) / 6).clamp(0, 1)
        rec, fake = g(t.cat([z, noise(n)]), c.repeat(2), q).chunk(2)
        diff = rec - y
        err = (diff.abs() * w).mean()
        cov = h.T @ h / n
        loss = 15 * err + 1.5 * (cov - t.eye(32, device=D)).square().mean()
        if adv:
            d.requires_grad_(True)
            a = t.cat([y, fake.detach(), rec.detach()])
            scores, aux = d(a, c.repeat(3))
            r, f, v = scores.chunk(3)
            dl = (
                F.relu(1 - r).mean()
                + 0.7 * F.relu(1 + f).mean()
                + 0.3 * F.relu(1 + v).mean()
                + 0.55 * F.cross_entropy(aux[:n], c // 3)
            )
            disc.zero_grad(set_to_none=True)
            dl.backward()
            disc.step()
            d.requires_grad_(False)
            logits, aux = d(t.cat([fake, rec]), c.repeat(2))
            loss = loss + adv * (
                -0.19 * logits.mean() + 0.11 * F.cross_entropy(aux, c.repeat(2) // 3)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(
                list(avg.parameters()),
                list(g.parameters()),
                0.04 if it < 800 else 0.012,
            )
        if it % 500 == 0 or it == steps:
            print(
                it,
                round(time.time() - tic, 1),
                round(float(err.detach()), 5),
                round(float(loss.detach()), 4),
                flush=True,
            )
            sample(avg, z0, c0, "step" + str(it))
            t.save(avg.state_dict(), ROOT / "latest.pt")
    t.save(avg.state_dict(), ROOT / "trained.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8500)
