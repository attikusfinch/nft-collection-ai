"""Distill restored images into one 8-bit output for each pixel, with a boundary loss."""

import time
import copy
import sys
import torch.nn.functional as F
from model import ROOT, D, t, base, Generator, levels, np
from restore import Restore
from network import noise
from PIL import Image


def pack(x):
    return x.reshape(-1, 16, 8, 16, 8).transpose(2, 3).reshape(4, -1, 64)


def smooth(x, k):
    return F.avg_pool2d(
        x[:, None], k, stride=1, padding=k // 2, count_include_pad=False
    )[:, 0]


def show(xs, name):
    panel = t.stack(xs, 1).view(-1, 8, 128, 128).transpose(1, 2).reshape(-1, 1024)
    Image.fromarray((panel.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(
        ROOT / name
    )


@t.no_grad()
def prepare(net):
    teacher = Generator(True).bootstrap()
    restore = Restore().to(D)
    restore.load_state_dict(t.load(ROOT / "restore.pt", weights_only=True))
    book = (
        t.tensor(np.fromfile("book.bin", "u1").reshape(-1, 16), device=D).float() / 255
    )
    all_c, all_z, targets = [], [], []
    for it in range(160):
        c = (
            t.tensor(base.themes, device=D)
            .view(4, 15)
            .gather(1, t.randint(15, (4, 16), device=D))
            .flatten()
        )
        z = noise(len(c))
        q = (teacher(z, c) * levels).round().long()
        k = (q[..., 0] << 9) | (q[..., 1] << 6) | (q[..., 2] << 3) | q[..., 3]
        src = base.images(book[k])
        y = (restore(src * 2 - 1) + 1) / 2
        # Restore contrast on a larger scale than the removed checkerboard.
        y = (y + 0.34 * (y - smooth(y, 7))).clamp(0, 1)
        all_c.append(c.view(4, 16))
        all_z.append(z.view(4, 16, 32))
        targets.append(y.view(4, 16, 128, 128).half())
        if it == 0:
            preview = (z, c, src, y)
    c = t.cat(all_c, 1)
    z = t.cat(all_z, 1)
    y = t.cat(targets, 1)
    # Fit each output phase by least squares to avoid noisy initialization.
    f = net(z[:, :128].reshape(-1, 32), c[:, :128].flatten(), features=True).view(
        4, -1, 64
    )
    f = t.cat([f, t.ones_like(f[:, :, :1])], 2).double()
    A = f.transpose(1, 2)
    reg = t.eye(65, device=D).double()
    sol = t.linalg.solve(A @ f + reg, A @ pack(y[:, :128]).double())
    net.layers[-1].w.copy_(sol[:, :64].transpose(1, 2))
    net.layers[-1].b.copy_(sol[:, 64])
    return c, z, y, preview


def run(steps):
    t.manual_seed(1173)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    net = Generator().bootstrap()
    c, z, y, example = prepare(net)
    avg = copy.deepcopy(net)
    opt = t.optim.AdamW(
        [
            {"params": list(net.layers[:3].parameters()) + [net.emb], "scale": 0.08},
            {"params": list(net.layers[3:5].parameters()), "scale": 0.5},
            {"params": net.layers[-1].parameters(), "scale": 1.0},
        ],
        fused=True,
    )
    row = t.arange(4, device=D)[:, None]
    weight = t.ones(127, device=D)
    weight[7::8] = 2.0
    tic = time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = g["scale"] * (0.000025 + 0.00045 * (1 - step / steps))
        idx = t.randint(c.shape[1], (4, 12), device=D)
        gt = y[row, idx].reshape(-1, 128, 128).float()
        out = net(z[row, idx].reshape(-1, 32), c[row, idx].flatten())
        err = out - gt
        loss = err.abs().mean()
        for p in (err, err.transpose(1, 2)):
            loss = loss + 0.4 * (p.diff(dim=2).abs() * weight).mean()
        # Give extra weight to object contours and eyes.
        edge = (gt - smooth(gt, 5)).abs().detach().clamp_max(0.25)
        loss = loss + 3 * (edge * err.abs()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.025)
        if step == 1 or step % 500 == 0 or step == steps:
            print(
                step,
                round(time.time() - tic, 1),
                float(err.abs().mean().detach() * 255),
                flush=True,
            )
            with t.no_grad():
                a, b, src, ref = example
                result = avg(a, b)
                show(
                    [src[::4], ref[::4], result[::4], (result - ref).abs()[::4] * 4],
                    "step%d.png" % step,
                )
                t.save(avg.state_dict(), ROOT / "pixels.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
