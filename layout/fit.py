"""Train only the spatial planner. Each group contains the same scene and coat."""

from planner import ROOT, D, t, Generator
from model import base, training_data
from network import noise
from learn import smooth, show
from clean import periodic
import torch.nn.functional as F
import time
import copy
import sys
import json


def layout(x, side):
    # Center-weighted luminance, normalized independently of exposure.
    small = F.avg_pool2d(x[:, None, 8:120, 8:120], 112 // side).flatten(1)
    return F.normalize(small - small.mean(1, keepdim=True)).view(-1, 4, side * side)


def similarities(x):
    # Compare same-coat images after reflection and +/- 8 px translations.
    y = F.avg_pool2d(x[:, None], 8)
    center = F.normalize(
        (y[:, :, 1:-1, 1:-1] - y[:, :, 1:-1, 1:-1].mean((2, 3), keepdim=True)).reshape(
            -1, 4, 196
        ),
        dim=2,
    )
    patches = F.unfold(y, 14).view(-1, 4, 14, 14, 9)
    sides = t.cat((patches, patches.flip(3)), 4).reshape(-1, 4, 196, 18)
    sides = F.normalize(sides - sides.mean(2, keepdim=True), dim=2)
    corr = (center[:, :, None, :, None] * sides[:, None]).sum(3).abs().amax(3)
    corr = t.maximum(corr, corr.transpose(1, 2))
    i, j = t.triu_indices(4, 4, 1, device=D)
    return corr[:, i, j]


def run(steps, amount):
    t.manual_seed(387)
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
        feat = t.cat([features(a, b) for a, b in zip(x.split(64), c.split(64))])
        target = t.zeros(63, feat.shape[1], device=D)
        for i in base.themes:
            target[i] = (
                feat[(c == i) & curated].mean(0) * 0.75 + feat[c == i].mean(0) * 0.25
            )
        target = F.normalize(target)

    net = Generator().initialize()
    teacher = copy.deepcopy(net).requires_grad_(False)
    avg = copy.deepcopy(net)
    themes = t.tensor(base.themes, device=D).view(4, 15)
    opt = t.optim.Adam(
        net.layers[2:4].parameters(), lr=0.0002, betas=(0.5, 0.99), fused=True
    )
    fixed = t.tensor(
        [s * 3 + (i // 4) for s in (3, 4, 6, 7, 13, 14, 17, 20) for i in range(8)],
        device=D,
    )
    z0 = noise(len(fixed))
    start = time.time()
    for it in range(steps):
        ix = t.randint(15, (4, 2), device=D)
        if it % 4 == 0:
            ix[3, 0] = 3 + it // 4 % 3
        labels = themes.gather(1, ix).flatten().repeat_interleave(4)
        z = noise(32)
        src = teacher(z, labels)
        result = net(z, labels)
        pix = t.cat((result[::4], src[::4])) * 2 - 1
        if it % 3 == 1:
            pix = pix.flip(2)
        if it % 3 == 2:
            i, j = t.randint(0, 9, (2,)).tolist()
            pix = pix[:, i : i + 120, j : j + 120]
        cls = labels[::4]
        light = t.randint(4, (len(cls),), device=D)
        emb = features(pix[:8], cls, light)
        with t.no_grad():
            old = features(pix[8:], cls, light)
        match = (emb * target[cls]).sum(1)
        limit = (old * target[cls]).sum(1)
        scene = cls // 3 - (cls >= 18).long()
        guide = F.cross_entropy(emb @ text.T * 45, scene, reduction="none")
        ref = F.cross_entropy(old @ text.T * 45, scene, reduction="none")
        loss_clip = (
            F.relu(limit - match - 0.012).mean()
            + 0.06 * F.relu(guide - ref - 0.07).mean()
        )
        b = layout(result, 14)
        spread = (
            F.relu(similarities(result) - 0.68 * similarities(src).clamp_min(0.32))
            .square()
            .mean()
        )
        layout_loss = 1 - (b * layout(src, 14)).sum(2).mean()
        high = result - smooth(result, 5)
        texture = (
            (high.abs().mean((1, 2)) - (src - smooth(src, 5)).abs().mean((1, 2)))
            .abs()
            .mean()
        )
        loss = (
            amount * spread
            + 0.14 * layout_loss
            + 0.2 * (src - result).abs().mean()
            + 1.1 * texture
            + 0.6 * periodic(high, 8)
            + 1.7 * loss_clip
        )
        opt.param_groups[0]["lr"] = 0.00016 * (1 - 0.78 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.025)
            if (it + 1) % 400 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(spread),
                    float(layout_loss),
                    float(guide.mean()),
                    float(match.mean()),
                    flush=True,
                )
                show(
                    [teacher(z0, fixed)[::2], avg(z0, fixed)[::2]],
                    ROOT / ("stepPose" + str(it + 1) + ".png"),
                )
                t.save(avg.state_dict(), ROOT / f"pose{it + 1}.pt")


if __name__ == "__main__":
    run(
        int(sys.argv[1]) if len(sys.argv) > 1 else 1600,
        float(sys.argv[2]) if len(sys.argv) > 2 else 1.55,
    )
