"""Train a balanced conditional GAN with full-image supervision and a grid penalty."""

import copy
import sys
import time
import json
from PIL import Image
import torch.nn.functional as F
from model import ROOT, Generator, t, D, base, group, training_data, levels
from fit import Critic
from network import noise, decode


@t.no_grad()
def data(codec):
    x, c, curated, keep = training_data()
    print("frames", len(keep), "curated", curated.sum(), flush=True)
    raw = t.cat([x, x.flip(2)])
    y = t.cat([codec.encode(base.tiles(b)) for b in raw.split(64)]).view(-1, 32, 32, 4)
    y = (y * levels).round() / levels
    c = c.repeat(2)
    # Balance themes, with extra weight on prior curated examples.
    weight = t.tensor(curated, device=D).repeat(2).float() + 0.65
    p = weight / t.bincount(c, weights=weight)[c]
    p = t.stack([p * (group(c) == i) for i in range(4)])
    return y, c, p, t.tensor(curated, device=D).repeat(2)


def detail(x):
    # Match energy at block boundaries to that inside blocks in real decoded images.
    feats = []
    for v in (x, x.transpose(1, 2)):
        g = v.diff(dim=2).abs().mean(1)
        feats += [g[:, j::4].mean(1) for j in range(4)]
        feats += [(v[:, :, 2:] - v[:, :, :-2]).abs().mean((1, 2))]
    return t.stack(feats, 1)


@t.no_grad()
def sample(net, z, c, it):
    import numpy as np

    y = decode(net(z, c)).byte().cpu().numpy()
    arr = np.vstack([np.hstack(row) for row in y.reshape(-1, 8, 128, 128)])
    Image.fromarray(arr).save(ROOT / ("step" + str(it) + ".png"))


def run(steps):
    t.manual_seed(438)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    codec = base.Codec().to(D)
    codec.load_state_dict(t.load("codec.pt", weights_only=True))
    codec.requires_grad_(False)
    real, c, p, curated = data(codec)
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

    def pixels(z):
        return base.images(codec.decode(z.flatten(1, 2))).clamp(-1, 1)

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
        feat = t.cat(
            [features(pixels(a), b) for a, b in zip(real.split(64), c.split(64))]
        )
        target = t.zeros(63, feat.shape[1], device=D)
        for i in base.themes:
            target[i] = (
                feat[(c == i) & curated].mean(0) * 0.75 + feat[c == i].mean(0) * 0.25
            )
        target = F.normalize(target)
        real_detail = t.cat([detail(pixels(x)) for x in real.split(96)])
        print("real gradients", real_detail.mean(0).tolist(), flush=True)
        # Pair draws within each group, with independent real examples for the critic.
        order = (
            t.multinomial(p, steps * 12, replacement=True)
            .view(4, steps, 12)
            .transpose(0, 1)
        )
    net = Generator().bootstrap()
    print("parameters", sum(v.numel() for v in net.parameters()), flush=True)
    avg = copy.deepcopy(net)
    critic = Critic().to(D)
    opt = t.optim.Adam(net.parameters(), lr=0.0001, betas=(0.5, 0.99), fused=True)
    disc = t.optim.Adam(critic.parameters(), lr=0.00028, betas=(0.0, 0.99), fused=True)
    c0 = t.tensor(
        [s * 3 + k % 3 for s in (3, 4, 6, 7, 13, 14, 18, 20) for k in range(8)],
        device=D,
    )
    assert (group(c0) == t.arange(4, device=D).repeat_interleave(16)).all()
    z0 = noise(len(c0))
    tic = time.time()
    for it in range(1, steps + 1):
        ix = order[it - 1].reshape(-1)
        label = c[order[it - 1, :, :6].repeat(1, 2).reshape(-1)]
        fake = net(noise(len(ix)), label)
        critic.requires_grad_(True)
        v, aux = critic(t.cat([real[ix], fake.detach()]), t.cat([c[ix], label]))
        a, b = v.chunk(2)
        dl = (
            F.relu(1 - a).mean()
            + F.relu(1 + b).mean()
            + 0.45 * F.cross_entropy(aux[:48], c[ix] // 3)
        )
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        critic.requires_grad_(False)
        value, aux = critic(fake, label)
        pix = pixels(fake)
        small = pix.view(4, 12, 128, 128)[:, :4].reshape(16, 128, 128)
        cls = label.view(4, 12)[:, :4].flatten()
        emb = features(small, cls)
        match = (emb * target[cls]).sum(1).mean()
        scene = cls // 3 - (cls >= 18).long()
        guide = F.cross_entropy(emb @ text.T * 45, scene)
        smooth = F.avg_pool2d(pix[:, None], 12).flatten(1)
        norm = F.normalize(smooth - smooth.mean(1, keepdim=True)).view(4, 12, -1)
        corr = (norm[:, :6] * norm[:, 6:]).sum(-1)
        variations = F.relu(corr - 0.15).mean()
        g = detail(pix)
        texture = (g.mean(0) - real_detail[ix].mean(0)).abs().mean()
        stripes = sum(
            (g[:, i + 3] - g[:, i : i + 3].mean(1)).abs().mean() for i in (0, 5)
        )
        loss = (
            -6 * match
            + 0.12 * guide
            - 0.16 * value.mean()
            + 0.10 * F.cross_entropy(aux, label // 3)
            + 0.77 * variations
            + 5 * texture
            + 0.85 * stripes
        )
        opt.param_groups[0]["lr"] = 0.000105 * (
            1 - 0.72 * max(0, (it / steps - 0.75) * 4)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.018)
        if it % 400 == 0 or it == steps or it == 1:
            print(
                it,
                round(time.time() - tic, 1),
                *[
                    round(float(n.detach()), 4)
                    for n in [match, guide, texture, variations]
                ],
                flush=True,
            )
            sample(avg, z0, c0, it)
            t.save(avg.state_dict(), ROOT / "wide.pt")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 3600)
