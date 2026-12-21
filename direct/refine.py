"""Tune the direct decoder on the same semantic guidance used by Experts."""

from model import ROOT, D, t, Generator, base, training_data, group
from learn import show, smooth
from network import noise
from sharpen import phase_loss
import torch.nn.functional as F
import time
import copy
import sys
import json


def run(steps):
    t.manual_seed(143)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    x, c, curated, _ = training_data()
    curated = t.as_tensor(curated, device=D)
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

    def features(x, labels):
        idx = ((x.detach() + 1) * 127.5).round().long()
        colors = palette[labels, t.randint(4, (len(x),), device=D)]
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
        feat = t.cat([features(a, b) for a, b in zip(x.split(64), c.split(64))])
        target = t.zeros(63, feat.shape[1], device=D)
        for i in base.themes:
            target[i] = (
                feat[(c == i) & curated].mean(0) * 0.75 + feat[c == i].mean(0) * 0.25
            )
        target = F.normalize(target)

    p = 1 / t.bincount(c)[c]
    prob = t.stack([p * (group(c) == i) for i in range(4)])
    order = (
        t.multinomial(prob, steps * 6, replacement=True)
        .view(4, steps, 6)
        .transpose(0, 1)
        .reshape(steps, 24)
    )
    net = Generator()
    net.load_state_dict(t.load(ROOT / "pixels.pt", weights_only=True))
    teacher = copy.deepcopy(net).requires_grad_(False)
    avg = copy.deepcopy(net)
    net.layers[:3].requires_grad_(False)
    net.emb.requires_grad_(False)
    optim = t.optim.Adam(
        net.layers[3:].parameters(), lr=0.000075, betas=(0.5, 0.99), fused=True
    )
    fixed = t.tensor(
        [s * 3 + j % 3 for s in (3, 4, 6, 7, 13, 14, 17, 20) for j in range(8)],
        device=D,
    )
    z0 = noise(len(fixed))
    start = time.time()
    for it in range(steps):
        label = c[order[it]]
        z = noise(len(label))
        src = teacher(z, label)
        result = net(z, label)
        pix = result * 2 - 1
        if it % 3 == 1:
            pix = pix.flip(2)
        if it % 3 == 2:
            i, j = t.randint(0, 9, (2,)).tolist()
            pix = pix[:, i : i + 120, j : j + 120]
        emb = features(pix, label)
        match = (emb * target[label]).sum(1).mean()
        scene = label // 3 - (label >= 18).long()
        guide = F.cross_entropy(emb @ text.T * 45, scene)
        edge = src - smooth(src, 5)
        err = (result - src - 0.22 * edge).abs()
        loss = (
            1.3 * (err * (1 + 4 * edge.abs())).mean()
            + 1.4 * smooth(result - src, 9).abs().mean()
        )
        loss += 1.75 * (phase_loss(result) + phase_loss(result.transpose(1, 2)))
        loss += 0.6 * (result - smooth(result, 3)).abs().mean()
        loss += 0.052 * guide - 1.65 * match
        optim.param_groups[0]["lr"] = 0.00011 * (1 - 0.75 * it / steps)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.025)
            if (it + 1) % 300 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(match),
                    float(err.mean()),
                    float(guide),
                    flush=True,
                )
                show(
                    [teacher(z0, fixed)[::2], avg(z0, fixed)[::2]],
                    "stepR" + str(it + 1) + ".png",
                )
                t.save(avg.state_dict(), ROOT / "refined.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1800)
