"""Detail supervision on faces, distillation of composition and within-pose variation."""

from network32 import HERE, PREV, Generator, Detail, t, D, base, show, json
from learn import smooth
from network import noise
from clean import periodic
from sharpen import phase_loss
import time
import copy
import sys


def run(branch, steps):
    t.manual_seed(76231 + branch)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    teacher = Generator().requires_grad_(False)
    teacher.load_state_dict(t.load(PREV / f"netref{branch}.pt", weights_only=True))
    net = Detail().adapt(teacher)
    net.emb.requires_grad_(False)
    net.layers[:3].requires_grad_(False)
    meta = json.loads((PREV / "references.json").read_text())
    ids = t.tensor(meta["ids"], device=D)[:, branch::2].flatten()
    raw, c, _ = base.pool()
    src = raw[ids] / 255
    labels = t.tensor(c, device=D, dtype=t.long)[ids]
    box = t.tensor(meta["boxes"], device=D)[:, branch::2].reshape(-1, 4)
    y, x = t.meshgrid(*[t.arange(128, device=D)] * 2, indexing="ij")
    a, b, w, h = box.float()[:, :, None, None].unbind(1)
    r = t.where(w > 0, w * 0.6, 37.0)
    fx = t.where(w > 0, a + w * 0.5, 64.0)
    fy = t.where(w > 0, b + h * 0.5, 64.0)
    face = t.exp(-((x - fx) ** 2 + (y - fy) ** 2) / r.square())
    avg = copy.deepcopy(net).requires_grad_(False)

    opt = t.optim.Adam(
        [
            dict(params=net.layers[3:4].parameters(), rate=0.000042),
            dict(params=net.layers[4:6].parameters(), rate=0.00011),
            dict(params=net.layers[6:].parameters(), rate=0.00047),
        ],
        betas=(0.72, 0.99),
        fused=True,
    )
    z0 = noise(240)
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0[:, :2] = bits.repeat(60, 1)
    vis = t.tensor(
        [s * 12 + j for s in [3, 4, 5, 6, 12, 13, 16, 19] for j in range(8)], device=D
    )
    start = time.time()

    with t.no_grad():
        show(teacher(z0, labels)[vis], HERE / f"preview-old{branch}.png", 8)
    for it in range(steps):
        row = (
            (t.arange(4, device=D)[:, None] * 60 + t.randint(60, (4, 8), device=D))
            .flatten()
            .repeat_interleave(2)
        )
        z = noise(len(row))
        z[:, :2] = bits[row % 4]
        old = teacher(z, labels[row])
        x = net(z, labels[row])
        face_weight = face[row]
        ref = src[row]
        # Keep low frequencies of each seed, recover reference details in the subject.
        low = smooth(old, 7)
        fine = ref - smooth(ref, 5)
        edge = (smooth(ref, 3) - smooth(ref, 7)).abs()
        w = (0.18 + 0.78 * face_weight + 1.5 * edge).clamp_max(1)
        target = (
            (old + 0.43 * (old - smooth(old, 5))).lerp(ref + 0.22 * fine, w).clamp(0, 1)
        )
        high = x - smooth(x, 5)

        def dist(v):
            return (v.square() + 0.00005).sqrt()

        loss = ((1 + 2.1 * face_weight + 3 * edge) * dist(x - target)).mean()
        loss += (
            0.9 * dist(smooth(x, 7) - low).mean()
            + 0.55 * dist(high - (target - smooth(target, 5))).mean()
        )
        err = x - target
        loss += 0.38 * (dist(err.diff(dim=1)).mean() + dist(err.diff(dim=2)).mean())
        loss += (
            0.44 * periodic(high, 8)
            + 0.32 * periodic(high, 4)
            + 0.27 * (phase_loss(x) + phase_loss(x.transpose(1, 2)))
        )

        def diff(v):
            return v[::2] - v[1::2]

        loss += 0.52 * dist(diff(smooth(x, 7)) - diff(low) * 1.2).mean()
        for group in opt.param_groups:
            group["lr"] = group["rate"] * (1 - 0.91 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.035)
            if (it + 1) % 600 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(loss),
                    float((x - old).abs().mean()),
                    flush=True,
                )
                show(avg(z0, labels)[vis], HERE / f"preview-{branch}-{it + 1}.png", 8)
                t.save(avg.state_dict(), HERE / f"net{branch}.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2400)
