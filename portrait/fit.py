"""Train geometry-preserving QAT decoders with continuous illumination and texture controls."""

from prepare import HERE, OLD, Generator, t, D, base, show, json, F
from network import noise
from clean import periodic
from sharpen import phase_loss
from learn import smooth
import copy
import time
import sys


@t.no_grad()
def initialize(stable):
    net = Generator()
    net.load_state_dict(
        t.load(OLD.parent / "layout" / "pose1200.pt", weights_only=True)
    )
    # Encode local class and style as a separable input. A bank handles 15 classes.
    net.emb.zero_()
    net.emb[base.themes, :15] = t.eye(15, device=D).repeat(4, 1)
    net.emb.requires_grad_(False)
    first = net.layers[0]
    first.w.zero_()
    first.b.zero_()
    for i in range(60):
        first.w[0, i, 32 + i // 4] = 1.0
        first.w[0, i, 0] = 1 if i & 1 else -1
        first.w[0, i, 1] = 1 if i & 2 else -1
        first.b[0, i] = -0.5
    # Additional lanes carry style-independent information and residual variation.
    first.w[0, 60:75, 32:47] = t.eye(15, device=D)
    first.w[0, 75:77, :2] = t.eye(2, device=D)
    first.w[0, 77:107, 2:32] = t.eye(30, device=D)
    first.b[0, 60:] = 0.5
    first.requires_grad_(False)
    net.layers[1].w.normal_(0, 0.18)
    net.layers[1].w[:, :, 77:] *= 0.05
    net.layers[1].b.copy_(0.5 + 0.5 * net.layers[1].w[:, :, :60].sum(2))
    if stable:
        # Orthogonal style codes avoid accidentally blending adjacent face targets.
        from scipy.linalg import hadamard

        w = net.layers[1].w
        w.zero_()
        w[0, :64, :60] = t.tensor(hadamard(64)[:, :60], device=D)
        w[0, 64:94, 77:107] = t.eye(30, device=D)
        net.layers[1].b.copy_(0.5 + 0.5 * w[:, :, :60].sum(2))
        net.layers[1].requires_grad_(False)
        net.layers[2].w[:, :, :64] = 0
        net.layers[2].w[:, :, 94:] = 0
        net.layers[3].w.normal_(0, 0.022)
        net.layers[3].b.fill_(0.5)
    return net


def run(branch, steps, tag, *, decoder=None):
    t.manual_seed(1727 + branch)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    net = initialize(bool(tag))
    if decoder is not None:
        net.layers[4:].load_state_dict(decoder)
    avg = copy.deepcopy(net).requires_grad_(False)
    meta = json.loads((HERE / "references.json").read_text())
    ix = t.tensor(meta["ids"], device=D)[:, branch::2].flatten()
    raw, c, _ = base.pool()
    src = raw[ix] / 255
    labels = t.tensor(c, device=D, dtype=t.long)[ix]
    assert labels.tolist() == [i for i in base.themes for _ in range(4)]
    box = t.tensor(meta["boxes"], device=D)[:, branch::2].reshape(-1, 4)
    u = t.linspace(-1, 1, 128, device=D)
    y, x = t.meshgrid(u, u, indexing="ij")
    a, b, w, h = box.float()[:, :, None, None].unbind(1)
    r = t.where(w > 0, w * 0.52, 32.0)
    fx = t.where(w > 0, a + w * 0.5, 64.0)
    fy = t.where(w > 0, b + h * 0.5, 61.0)
    face = t.exp(
        -(((x + 1) * 63.5 - fx) ** 2 + ((y + 1) * 63.5 - fy) ** 2) / r.square()
    )
    # Lighting can vary independently of the eye, nose and ear geometry.
    fields = t.stack(
        [
            x,
            y,
            2 * x * y,
            x.square() - y.square(),
            (x.square() + y.square() - 0.6),
            t.ones_like(x),
        ]
    )
    weight = 1 + 2.6 * face + 2.2 * (src - smooth(src, 7)).abs()
    opt = t.optim.AdamW(
        net.layers[1:].parameters(),
        lr=0.001,
        betas=(0.85, 0.99),
        fused=True,
        weight_decay=0.001,
    )
    start = time.time()
    z0 = noise(240)
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0[:, :2] = bits.repeat(60, 1)
    vis = t.tensor(
        [s * 12 + j for s in [3, 4, 5, 6, 12, 13, 16, 19] for j in range(8)], device=D
    )
    for it in range(steps):
        row = (
            t.arange(4, device=D)[:, None] * 60 + t.randint(60, (4, 20), device=D)
        ).flatten()
        z = noise(len(row))
        z[:, :2] = bits[row % 4]
        mod = ((z[:, 2:8] - 0.5) * 4).clamp(-1.4, 1.4)
        light = (mod @ fields.flatten(1)).view(-1, 128, 128)
        goal = (
            src[row]
            + (0.085 - 0.060 * face[row]) * light
            + 0.22 * (z[:, 8, None, None] - 0.5) * (src[row] - 0.5)
        ).clamp(0, 1)
        out = net(z, labels[row])
        err = out - goal
        p = it / steps

        def penalty(x):
            return (x.square() + 0.00012).sqrt()

        def edges(x):
            return penalty(x.diff(dim=2)).mean() + penalty(x.diff(dim=1)).mean()

        loss = (weight[row] * penalty(err)).mean() + 0.42 * (
            weight[row] * err.square()
        ).mean()
        loss += 0.28 * edges(err) + 0.25 * edges(F.avg_pool2d(err[:, None], 2)[:, 0])
        if p > 0.35:
            loss += 0.38 * periodic(out - smooth(out, 5), 8) + 0.20 * (
                phase_loss(out) + phase_loss(out.transpose(1, 2))
            )
        opt.param_groups[0]["lr"] = 0.0016 * (1 - 0.95 * p) ** 1.3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.045)
            if (it + 1) % 500 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 2),
                    round(float(err.abs().mean() * 255), 2),
                    round(float(loss), 4),
                    flush=True,
                )
                show(
                    avg(z0, labels)[vis],
                    HERE / f"preview-{tag}{branch}-{it + 1}.png",
                    8,
                )
                t.save(avg.state_dict(), HERE / f"net{tag}{branch}.pt")


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        int(sys.argv[2]) if len(sys.argv) > 2 else 5000,
        sys.argv[3] if len(sys.argv) > 3 else "",
    )
