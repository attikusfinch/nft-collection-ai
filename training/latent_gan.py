"""Exploratory adversarial training in quantized 32x32x4 space. Separate from deployed weights."""

from train import *
import copy
from torch.nn.utils import spectral_norm as sn


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        prev = 4
        for n in (32, 64, 128):
            layers.extend([sn(nn.Conv2d(prev, n, 4, 2, 1)), nn.LeakyReLU(0.2)])
            prev = n
        self.cnn = nn.Sequential(*layers)
        self.hidden = sn(nn.Linear(2048, 256))
        self.out = sn(nn.Linear(256, 1))
        self.aux = nn.Linear(256, 21)
        self.cond = nn.Embedding(63, 256)
        self.scene = nn.Embedding(21, 256)

    def forward(self, x, c):
        h = F.leaky_relu(self.hidden(self.cnn(x).flatten(1)), 0.2)
        v = self.cond(c) + self.scene(c // 3)
        return self.out(h).squeeze(1) + (v * h).sum(1) / 16, self.aux(h)


def augment(x):
    n = len(x)
    x = x * 2 - 1
    s = t.rand(n, 5, device=D)
    grid = t.stack(
        [
            (s[:, 1] * 0.2 + 0.9),
            s[:, 1] * 0,
            (s[:, 2] - 0.5) * 0.20,
            s[:, 0] * 0,
            s[:, 1] * 0.2 + 0.9,
            (s[:, 3] - 0.5) * 0.20,
        ],
        1,
    ).reshape(-1, 2, 3)
    return (
        F.grid_sample(
            x,
            F.affine_grid(grid, x.size(), align_corners=False),
            padding_mode="reflection",
            align_corners=False,
        )
        + (s[:, 4, None, None, None] - 0.5) * 0.14
    )


def main(steps):
    t.manual_seed(2381)
    t.backends.cuda.matmul.allow_tf32 = True
    codec = Codec().cuda()
    codec.load_state_dict(t.load("codec.pt", weights_only=True))
    with t.no_grad():
        data, _, _ = pool()
        ref = data[json.loads(Path("prior.json").read_text())] / 127.5 - 1
        codes = t.cat([codec.encode(tiles(x)) for x in ref.split(128)])
        target = codes.view(60, 32, 4096)[:, :16].reshape(10, 96, 4096)
        real = ((codes * levels).round() / levels).reshape(60, 32, 32, 32, 4)
    g = nn.ModuleList([Layer(*p, center=i == 2) for i, p in enumerate(spec)])
    with t.no_grad():
        g[2].w.mul_(0.08)
        g[2].b.copy_(target.mean(1))
    d = Critic().cuda()
    ema = copy.deepcopy(g)
    opt = t.optim.AdamW(g.parameters(), lr=0.0018, fused=True)
    crit = t.optim.Adam(d.parameters(), lr=0.00023, betas=(0.0, 0.99), fused=True)
    base = inputs([(i, k << 15) for i, k in keys])[1][:, :16].view(10, 96, 16)
    lut = t.tensor(table, device=D).float() / 63
    group = t.arange(10, device=D)[:, None]
    cats = t.tensor(themes, device=D)
    for step in range(steps):
        early = step < 1100
        if step == 1100:
            opt = t.optim.Adam(
                g.parameters(), lr=0.00016, betas=(0.4, 0.99), fused=True
            )
        q = min(1, step / (steps * 0.75))
        slot = t.randint(96, (10, 10), device=D)
        ix = (slot // 16 + 6 * group).flatten()
        c = cats[ix]
        cond = base[group, slot]
        coords = t.randint(256, (10, 10, 2), device=D)
        if early:
            coords.fill_(128)
        x = t.cat([cond, lut[coords].flatten(2)], 2)
        anchored = t.cat([cond, lut[128].repeat(10, 10, 2)], 2)
        h = g[1](g[0](t.cat([x, anchored], 1), q), q)
        sample, match = g[2](h, q, True).chunk(2, dim=1)
        loss = (match - target[group, slot]).square().mean()
        if not early:
            sample = sample.reshape(-1, 32, 32, 4).clamp(0, 1)
            fake = (
                sample + ((sample * levels).round() / levels - sample).detach()
            ).permute(0, 3, 1, 2)
            true = real[ix, t.randint(32, (len(ix),), device=D)].permute(0, 3, 1, 2)
            d.requires_grad_(True)
            logits, aux = d(augment(t.cat([true, fake.detach()])), c.repeat(2))
            a, b = logits.chunk(2)
            dl = (
                F.relu(1 - a).mean()
                + F.relu(1 + b).mean()
                + 0.5 * F.cross_entropy(aux[: len(c)], c // 3)
            )
            crit.zero_grad(set_to_none=True)
            dl.backward()
            crit.step()
            d.requires_grad_(False)
            logits, aux = d(augment(fake), c)
            loss = 16 * loss - logits.mean() + 0.35 * F.cross_entropy(aux, c // 3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(
                list(ema.parameters()), list(g.parameters()), 0.04 if early else 0.012
            )
        if step % 400 == 0:
            print(step, float(loss.detach()), flush=True)
    export(ema, "adversarial.bin")


if __name__ == "__main__":
    main(int(sys.argv[1]))
