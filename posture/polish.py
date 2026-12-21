"""Restore within-view variation and reduce high-frequency phase bias after CLIP."""

from data import ROOT, PREV, D, t, base, show
from planner import Generator
from network import noise
from clean import periodic
from sharpen import phase_loss
from learn import smooth
import torch.nn.functional as F
import copy


def coarse(x):
    x = F.avg_pool2d(x[:, None], 8).flatten(1)
    return F.normalize(x - x.mean(1, keepdim=True))


def run():
    t.manual_seed(871)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    net = Generator()
    net.load_state_dict(t.load(ROOT / "pose3000.pt", weights_only=True))
    net.emb.requires_grad_(False)
    teacher = copy.deepcopy(net).requires_grad_(False)
    prior = Generator().requires_grad_(False)
    prior.load_state_dict(t.load(PREV / "pose1200.pt", weights_only=True))
    avg = copy.deepcopy(teacher)
    opt = t.optim.Adam(net.layers.parameters(), betas=(0.5, 0.99), fused=True)
    fixed = t.tensor(
        [s * 3 + j // 4 for s in (3, 4, 6, 7, 13, 14, 17, 20) for j in range(8)],
        device=D,
    )
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0 = noise(len(fixed))
    z0[:, :2] = bits.repeat(16, 1)
    themes = t.tensor(base.themes, device=D).view(4, 15)
    for it in range(1400):
        label = (
            themes.gather(1, t.randint(15, (4, 6), device=D))
            .flatten()
            .repeat_interleave(2)
        )
        z = noise(48)
        z[:, :2] = bits[t.randint(4, (24,), device=D).repeat_interleave(2)]
        src = teacher(z, label)
        old = prior(z, label)
        x = net(z, label)
        high = src - smooth(src, 5)
        phase = (
            high.view(-1, 16, 8, 16, 8)
            .mean((1, 3), keepdim=True)
            .expand(-1, 16, -1, 16, -1)
            .reshape_as(src)
        )
        clean = src - 0.9 * phase
        edge = (smooth(clean, 3) - smooth(clean, 9)).abs()
        goal = clean + (smooth(clean, 3) - clean) * (0.49 - 6 * edge).clamp_min(0.04)
        hp = x - smooth(x, 5)

        def diff(v):
            return v[::2] - v[1::2]

        contrast = diff(coarse(x))
        distance = contrast.square().sum(1)
        target = diff(coarse(old))
        spread = F.relu(
            0.75 * target.square().sum(1).clamp(0.18, 1.2) - distance
        ).mean()
        loss = ((x - goal).abs() * (1 + 4 * edge)).mean() + 0.25 * smooth(
            x - src, 5
        ).abs().mean()
        loss += 1.25 * periodic(hp, 8) + 0.27 * periodic(hp, 16)
        loss += 0.45 * (phase_loss(x) + phase_loss(x.transpose(1, 2)))
        loss += 0.29 * spread - 0.035 * F.cosine_similarity(contrast, target).mean()
        opt.param_groups[0]["lr"] = 0.000098 * (1 - 0.8 * it / 1400)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.035)
            if (it + 1) % 350 == 0:
                print(
                    it + 1,
                    float(distance.mean()),
                    float(spread),
                    float((x - src).abs().mean()),
                    flush=True,
                )
                show(avg(z0, fixed), "stepPolish" + str(it + 1) + ".png")
                t.save(avg.state_dict(), ROOT / f"clean{it + 1}.pt")


if __name__ == "__main__":
    run()
