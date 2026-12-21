"""Optional guidance from full resolution images. CLIP is no longer an independent judge."""

import copy
import sys
import time
from fit import prepare, Critic, sample
from network import ROOT, D, Generator, base, noise, t, json
import torch.nn.functional as F


def run(steps, diverse=False):
    t.manual_seed(544)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    train, c = prepare()
    model, _, _ = base.clip_model()
    model.requires_grad_(False)
    model.visual.half()
    book = base.Codec().to(D)
    book.load_state_dict(t.load("codec.pt", weights_only=True))
    book.requires_grad_(False)
    pal = t.zeros(63, 4, 256, 3, device=D)
    for i, p in enumerate(json.loads(open("palettes.json").read())):
        if i in base.themes:
            pal[i] = t.tensor(p, device=D).view(4, 256, 3) / 255
    mean = t.tensor([0.48145466, 0.4578275, 0.40821073], device=D)
    std = t.tensor([0.26862954, 0.26130258, 0.27577711], device=D)

    def features(x, theme):
        lum = base.images(book.decode(x.flatten(1, 2))).clamp(-1, 1)
        idx = ((lum.detach() + 1) * 127.5).round().long()
        palette = pal[theme, t.randint(4, (len(x),), device=D)]
        y = palette[t.arange(len(x), device=D)[:, None, None], idx]
        # Palette values in the forward pass, luminance derivative in backprop.
        y = y + 0.5 * (lum - lum.detach())[..., None]
        inp = ((y - mean) / std).permute(0, 3, 1, 2)
        inp = F.interpolate(inp, size=224, mode="bicubic", align_corners=False)
        return F.normalize(model.visual(inp.half()).float())

    with t.no_grad():
        feats = t.cat([features(x, y) for x, y in zip(train.split(48), c.split(48))])
        target = t.zeros(63, feats.shape[1], device=D)
        for i in base.themes:
            target[i] = feats[c == i].mean(0)
        target = F.normalize(target)
    # Pair independently sampled latent codes with the same scene and coat.
    # Match changes at low resolution only, so speckle cannot satisfy diversity.
    net = Generator()
    net.load_state_dict(
        t.load(ROOT / ("refined.pt" if diverse else "trained.pt"), weights_only=True)
    )
    avg = copy.deepcopy(net)
    critic = Critic().to(D)
    opt = t.optim.Adam(
        net.parameters(),
        lr=0.00008 if diverse else 0.00012,
        betas=(0.5, 0.99),
        fused=True,
    )
    disc = t.optim.Adam(critic.parameters(), lr=0.0003, betas=(0.0, 0.99), fused=True)
    c0 = t.tensor(
        [s * 3 + k % 3 for s in (6, 3, 13, 18, 14, 4) for k in range(8)], device=D
    )
    z0 = noise(len(c0))
    tic = time.time()
    for it in range(1, steps + 1):
        idx = t.randint(len(train), (48,), device=D)
        if diverse:
            idx = idx[:24].repeat(2)
        label = c[idx]
        fake = net(noise(len(idx)), label, 1)
        critic.requires_grad_(True)
        logits, aux = critic(t.cat([train[idx], fake.detach()]), label.repeat(2))
        r, f = logits.chunk(2)
        dl = (
            F.relu(1 - r).mean()
            + F.relu(1 + f).mean()
            + 0.3 * F.cross_entropy(aux[: len(idx)], label // 3)
        )
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        critic.requires_grad_(False)
        value, a = critic(fake, label)
        emb = features(fake[:16], label[:16])
        match = (emb * target[label[:16]]).sum(1).mean()
        diff = (fake[:24, :, :, 0] - fake[24:, :, :, 0]).abs().mean()
        loss = (
            -8 * match
            - 0.14 * value.mean()
            + 0.06 * F.cross_entropy(a, label // 3)
            - 0.35 * diff
        )
        if diverse:
            pooled = F.avg_pool2d(fake[..., 0].unsqueeze(1), 4).flatten(1)
            norm = F.normalize(pooled - pooled.mean(1, keepdim=True))
            corr = (norm[:24] * norm[24:]).sum(1)
            # Discourage silhouettes collapsing within a condition, preserve local detail.
            corners = F.avg_pool2d(fake[..., 0].unsqueeze(1), 2)
            dx = fake[..., 0].diff(dim=2).abs().mean((1, 2))
            dy = fake[..., 0].diff(dim=1).abs().mean((1, 2))
            loss = (
                loss
                + 0.68 * F.relu(corr - 0.28).mean()
                + 1.6 * (F.relu(0.08 - dx) + F.relu(0.08 - dy)).mean()
            )
            loss = (
                loss
                + 0.7
                * F.relu(
                    0.17 - (corners[:24] - corners[24:]).abs().mean((1, 2, 3))
                ).mean()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        with t.no_grad():
            t._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 0.025)
        if it % 250 == 0 or it == steps:
            print(
                it,
                round(time.time() - tic, 1),
                round(float(match.detach()), 4),
                flush=True,
            )
            sample(avg, z0, c0, ("stepD" if diverse else "stepR") + str(it))
            t.save(avg.state_dict(), ROOT / ("diverse.pt" if diverse else "refined.pt"))


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2200, "--diverse" in sys.argv)
