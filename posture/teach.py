"""Learn an alternate pose-conditioned decoder from coarse teacher geometry."""

from data import ROOT, PREV, D, t, training_data, show
from planner import Generator
from learn import smooth
from network import noise
from clean import periodic
from sharpen import phase_loss
import torch.nn.functional as F
import copy
import time
import sys


def targets(x):
    meta = t.load(ROOT / "ranked.pt", weights_only=True)
    # Prefer distinct compositions within the top-ranked view examples.
    ids = meta["ids"]
    pts = F.avg_pool2d(x[ids.flatten(), None], 8).view(60, -1, 256)
    pts = F.normalize(pts - pts.mean(2, keepdim=True), dim=2)
    score = pts @ pts.transpose(1, 2)
    ix = t.zeros((60, 4), device=D, dtype=t.long)
    rows = t.arange(60, device=D)
    for j in range(1, 4):
        ix[:, j] = (
            score[rows[:, None], ix[:, :j]].amax(1) + 0.036 * t.arange(16, device=D)
        ).argmin(1)
    return ids.gather(1, ix)


def train(steps):
    t.manual_seed(7471)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    x, c, _, keep = training_data()
    ids = targets(x)
    show((x[ids[::3]].flatten(0, 1) + 1) / 2, "stepTeachers.png", 4)
    net = Generator()
    net.load_state_dict(t.load(PREV / "pose1200.pt", weights_only=True))
    net.emb.requires_grad_(False)
    avg = copy.deepcopy(net).requires_grad_(False)
    opt = t.optim.AdamW(
        net.layers.parameters(), lr=0.0006, betas=(0.85, 0.99), fused=True
    )
    start = time.time()
    row = t.arange(4, device=D)[:, None]
    fixed = t.tensor(
        [s * 3 + j // 4 for s in (3, 4, 6, 7, 13, 14, 17, 20) for j in range(8)],
        device=D,
    )
    z0 = noise(len(fixed))
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0[:, :2] = bits.repeat(16, 1)
    for it in range(steps):
        k = (row * 15 + t.randint(15, (4, 16), device=D)).flatten()
        style = t.randint(4, (64,), device=D)
        target = ids[k, style]
        label = c[target]
        z = noise(64)
        z[:, :2] = bits[style]
        # Pose stays fixed while residual noise controls translation, scale and angle.
        p = (z[:, 2:8] - 0.5) * 2
        u = 1 + 0.19 * p[:, 0]
        v = 0.24 * p[:, 1]
        matrix = t.stack(
            [u, v, 0.32 * p[:, 2], -v, u + 0.10 * p[:, 3], 0.26 * p[:, 4]], 1
        ).view(-1, 2, 3)
        im = x[target, None] * 0.5 + 0.5
        y = F.grid_sample(
            im,
            F.affine_grid(matrix, im.size(), align_corners=False),
            padding_mode="reflection",
            align_corners=False,
        )[:, 0]
        y = (y + 0.07 * p[:, 5, None, None]).clamp(0, 1)
        out = net(z, label)
        err = out - y
        rough = F.avg_pool2d(err[:, None], 8).abs().mean()
        loss = (
            err.abs().mean()
            + 0.7 * rough
            + 0.32 * (err.diff(dim=2).abs().mean() + err.diff(dim=1).abs().mean())
        )
        loss += 0.5 * (
            phase_loss(out) + phase_loss(out.transpose(1, 2))
        ) + 0.35 * periodic(out - smooth(out, 5), 8)
        opt.param_groups[0]["lr"] = 0.00085 * (1 - 0.85 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.03)
            if (it + 1) % 600 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(err.abs().mean()),
                    float(rough),
                    flush=True,
                )
                show(avg(z0, fixed), "stepTeach" + str(it + 1) + ".png")
                t.save(avg.state_dict(), ROOT / "trained.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 3600)
