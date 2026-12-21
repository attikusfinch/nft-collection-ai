"""Suppress phase-locked residuals in the exported decoder, without a TVM filter."""

from model import ROOT, D, t, Generator, base
from network import noise
from learn import smooth, show
from sharpen import phase_loss
import copy


def periodic(x, k):
    return x.reshape(-1, 128 // k, k, 128 // k, k).mean((1, 3)).abs().mean()


def run(steps=950):
    t.manual_seed(175)
    net = Generator()
    net.load_state_dict(t.load(ROOT / "refined.pt", weights_only=True))
    teacher = copy.deepcopy(net).requires_grad_(False)
    avg = copy.deepcopy(net)
    net.layers[:4].requires_grad_(False)
    net.emb.requires_grad_(False)
    optim = t.optim.Adam(net.layers[4:].parameters(), betas=(0.6, 0.99), fused=True)
    themes = t.tensor(base.themes, device=D).view(4, 15)
    fixed = t.tensor(
        [s * 3 + j % 3 for s in (3, 4, 6, 7, 13, 14, 17, 20) for j in range(8)],
        device=D,
    )
    z0 = noise(len(fixed))
    for it in range(steps):
        label = themes.gather(1, t.randint(15, (4, 12), device=D)).flatten()
        z = noise(len(label))
        src = teacher(z, label)
        x = net(z, label)
        with t.no_grad():
            high = src - smooth(src, 5)
            phase = (
                high.view(-1, 16, 8, 16, 8)
                .mean((1, 3), keepdim=True)
                .expand(-1, 16, -1, 16, -1)
                .reshape_as(src)
            )
            clean = src - phase
            edge = (smooth(clean, 3) - smooth(clean, 9)).abs()
            goal = clean + (smooth(clean, 3) - clean) * (0.45 - 5 * edge).clamp_min(
                0.03
            )
        hp = x - smooth(x, 5)
        loss = ((x - goal).abs() * (1 + 4 * edge)).mean() + 0.65 * smooth(
            x - src, 5
        ).abs().mean()
        loss += 1.25 * periodic(hp, 8) + 0.35 * periodic(hp, 16)
        loss += 0.5 * (phase_loss(x) + phase_loss(x.transpose(1, 2)))
        optim.param_groups[0]["lr"] = 0.000085 * (1 - 0.85 * it / steps)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.04)
            if (it + 1) % 250 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    float(loss),
                    float(periodic(hp, 8)),
                    float((x - src).abs().mean()),
                    flush=True,
                )
                show(
                    [teacher(z0, fixed)[::2], avg(z0, fixed)[::2]],
                    "stepC" + str(it + 1) + ".png",
                )
    t.save(avg.state_dict(), ROOT / "clean.pt")


if __name__ == "__main__":
    run()
