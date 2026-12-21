"""Fine tune an independent branch, conditioning on pose examples without a pixel lookup."""

from data import ROOT, PREV, D, t, training_data, base, show
from planner import Generator
from teach import targets
from learn import smooth
from network import noise
from clean import periodic
from sharpen import phase_loss

import torch.nn.functional as F
import open_clip
import json
import copy
import time
import sys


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


def train(steps):
    t.manual_seed(481)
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

    with t.no_grad():
        ids = targets(x)
        txt = open_clip.get_tokenizer("ViT-B-32")(
            [
                "a kitten facing to the side in profile",
                "full body photo of a little kitten walking on all fours, with a tail",
                "a cute fluffy kitten looking up",
                "a cute kitten curled up asleep",
                "a kitten looking straight ahead at the camera",
            ]
        ).to(D)
        view = model.encode_text(txt, normalize=True)
    net = Generator()
    net.load_state_dict(t.load(PREV / "pose1200.pt", weights_only=True))
    net.emb.requires_grad_(False)
    teacher = copy.deepcopy(net).requires_grad_(False)
    avg = copy.deepcopy(net).requires_grad_(False)
    opt = t.optim.Adam(net.layers.parameters(), betas=(0.55, 0.99), fused=True)
    start = time.time()
    fixed = t.tensor(
        [s * 3 + j // 4 for s in (3, 4, 6, 7, 13, 14, 17, 20) for j in range(8)],
        device=D,
    )
    bits = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=D)
    z0 = noise(len(fixed))
    z0[:, :2] = bits.repeat(16, 1)
    row = t.arange(4, device=D)[:, None]
    for it in range(steps):
        key = (
            (row * 15 + t.randint(15, (4, 2), device=D)).flatten().repeat_interleave(4)
        )
        if it % 4 == 0:
            key[-4:] = 45 + 3 + it // 4 % 3
        style = t.arange(32, device=D) % 4
        ix = ids[key, style]
        label = c[ix]
        z = noise(32)
        src = teacher(z, label)
        z[:, :2] = bits[style]
        out = net(z, label)
        subset = t.arange(16, device=D) * 2 + it % 2
        pix = out[subset] * 2 - 1
        if it % 3 == 1:
            pix = pix.flip(2)
        if it % 3 == 2:
            i, j = t.randint(0, 9, (2,)).tolist()
            pix = pix[:, i : i + 120, j : j + 120]
        cls = label[subset]
        scene = cls // 3 - (cls >= 18).long()
        emb = features(pix, cls)
        aim = F.normalize(0.68 * feat[ix[subset]] + 0.32 * target[cls])
        match = (emb * aim).sum(1)
        guide = F.cross_entropy(emb @ text.T * 45, scene)
        logits = emb @ view.T * 55
        pose = F.cross_entropy(logits, style[subset])
        # Weak geometric target. Let the semantic and texture losses retain fine details.
        a = F.avg_pool2d(out[:, None], 8).flatten(1)
        b = F.avg_pool2d(x[ix, None], 8).flatten(1)
        corr = F.cosine_similarity(
            a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        )
        diff = F.relu(similarities(out) - 0.39).square().mean()
        high = out - smooth(out, 5)
        tex = (
            (high.abs().mean((1, 2)) - (src - smooth(src, 5)).abs().mean((1, 2)))
            .abs()
            .mean()
        )
        loss = (
            -2.1 * match.mean()
            + 0.12 * guide
            + 0.052 * pose
            - 0.11 * corr.mean()
            + 0.46 * diff
        )
        loss += (
            0.35 * (phase_loss(out) + phase_loss(out.transpose(1, 2)))
            + 0.72 * periodic(high, 8)
            + 2 * tex
        )
        loss += 0.12 * (src - out).abs().mean()
        opt.param_groups[0]["lr"] = 0.00017 * (1 - 0.72 * it / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.025)
            if (it + 1) % 500 == 0 or it + 1 == steps:
                print(
                    it + 1,
                    round(time.time() - start, 1),
                    float(match.mean()),
                    float(guide),
                    float(pose),
                    float(corr.mean()),
                    flush=True,
                )
                show(avg(z0, fixed), "stepView" + str(it + 1) + ".png")
                t.save(avg.state_dict(), ROOT / f"pose{it + 1}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
