"""Preserve face structure and recover variation in the surrounding scene."""

from prepare import HERE, Generator, t, D, base, show, json, F
from learn import smooth
from network import noise
from clean import periodic
from sharpen import phase_loss
import copy
import time
import sys


def run(branch, steps, *, spread_weight=0.22):
    t.manual_seed(361 + branch)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    net = Generator()
    net.load_state_dict(t.load(HERE / f"netstable{branch}.pt", weights_only=True))
    net.emb.requires_grad_(False)
    net.layers[:2].requires_grad_(False)
    meta = json.loads((HERE / "references.json").read_text())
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
    teacher = copy.deepcopy(avg)
    opt = t.optim.Adam(
        net.layers[2:].parameters(), lr=0.0001, betas=(0.55, 0.99), fused=True
    )
    model, _, text = base.clip_model()
    text = text.detach()
    model.requires_grad_(False)
    model.visual.half()
    palette = t.zeros(63, 4, 256, 3, device=D)
    for i, colors in enumerate(json.loads(open("palettes.json").read())):
        if i in base.themes:
            palette[i] = t.tensor(colors, device=D).reshape(4, 256, 3) / 255
    mean = t.tensor([0.48145466, 0.4578275, 0.40821073], device=D)
    std = t.tensor([0.26862954, 0.26130258, 0.27577711], device=D)

    def features(x, labels, light=None):
        idx = ((x.detach() + 1) * 127.5).round().long()
        if light is None:
            light = t.randint(4, (len(x),), device=D)
        colors = palette[labels, light]
        y = (
            colors[t.arange(len(x), device=D)[:, None, None], idx]
            + 0.5 * (x - x.detach())[..., None]
        )
        inp = F.interpolate(
            ((y - mean) / std).permute(0, 3, 1, 2),
            size=224,
            mode="bicubic",
            align_corners=False,
        )
        return F.normalize(model.visual(inp.half()).float())

    with t.no_grad():
        ref = t.cat(
            [features(a * 2 - 1, b) for a, b in zip(src.split(40), labels.split(40))]
        )
    z0 = noise(240)
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0[:, :2] = bits.repeat(60, 1)
    vis = t.tensor(
        [s * 12 + j for s in [3, 4, 5, 6, 12, 13, 16, 19] for j in range(8)], device=D
    )
    start = time.time()

    def coarse(x):
        x = F.avg_pool2d(x[:, None], 8).flatten(1)
        return F.normalize(x - x.mean(1, keepdim=True))

    for it in range(steps):
        row = (
            (t.arange(4, device=D)[:, None] * 60 + t.randint(60, (4, 4), device=D))
            .flatten()
            .repeat_interleave(2)
        )
        z = noise(len(row))
        z[:, :2] = bits[row % 4]
        goal = teacher(z, labels[row])
        out = net(z, labels[row])
        sel = row[::2]
        pix = out[::2] * 2 - 1
        if it % 2:
            pix = pix.flip(2)
        i, j = t.randint(0, 9, (2,)).tolist()
        emb = features(pix[:, i : i + 120, j : j + 120], labels[sel])
        match = (emb * ref[sel]).sum(1)
        scene = labels[sel] // 3 - (labels[sel] >= 18).long()
        guide = F.cross_entropy(emb @ text.T * 55, scene)
        mask = face[row]
        # Anchor eyes, muzzle and contours. Protect the center when no box is available.
        err = out - goal
        anchor = (
            (err.abs() + 0.6 * (err - smooth(err, 5)).abs()) * (0.28 + 4.0 * mask)
        ).mean()
        high = out - smooth(out, 5)
        a, b = coarse(out)[::2], coarse(out)[1::2]
        diff = (a - b).square().sum(1)
        spread = F.relu(0.58 - diff).mean()
        loss = 2.1 * anchor + 0.088 * guide - 0.73 * match.mean() + spread_weight * spread
        loss += (
            0.85 * periodic(high, 8)
            + 0.2 * periodic(high, 16)
            + 0.55 * (phase_loss(out) + phase_loss(out.transpose(1, 2)))
        )
        opt.param_groups[0]["lr"] = 0.00020 * (1 - 0.82 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.03)
            if (it + 1) % 400 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 2),
                    float(anchor),
                    float(match.mean()),
                    float(guide),
                    float(diff.mean()),
                    flush=True,
                )
                show(
                    avg(z0, labels)[vis], HERE / f"preview-ref{branch}-{it + 1}.png", 8
                )
                t.save(avg.state_dict(), HERE / f"netref{branch}.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1600)
