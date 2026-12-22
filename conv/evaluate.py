"""Paired evaluation. CLIP was used for guidance. A separate CNN never sees generated samples."""

from network import ROOT, t, D, base, dataset, json, nn
from integer import Integer, export
import torch.nn.functional as F
import sys
from PIL import Image

import numpy as np
from pathlib import Path
import measure as m

pal = {
    i: np.array(p, dtype="u1").reshape(4, 256, 3)
    for i, p in enumerate(json.loads(Path("palettes.json").read_text()))
    if i in m.themes
}


def rgb(x, ids):
    return [
        Image.fromarray(pal[i][(s ^ (s >> 7) ^ (s >> 14)) & 3][y])
        for y, (i, s) in zip(x.byte().cpu().numpy(), ids)
    ]


def features(x):
    return t.cat([m.phi(b) for b in x.split(160)])


def classify(x, ids, clip):
    net, pre, text = clip
    data = t.stack([pre(p) for p in rgb(x, ids)])
    pred = t.cat(
        [
            (net.encode_image(b.to(D), normalize=True) @ text.T).argmax(1)
            for b in data.split(32)
        ]
    )
    return np.array([m.scenes[j] == i // 3 for j, (i, s) in zip(pred.tolist(), ids)])


def probe(examples=None):
    raw, c = dataset()[:2] if examples is None else examples
    t.manual_seed(820)
    x = F.avg_pool2d(raw[:, None], 2)
    layers = []
    channels = 1
    for n in (32, 48, 80, 128):
        layers.extend(
            [
                nn.Conv2d(channels, n, 3, padding=1, stride=2),
                nn.BatchNorm2d(n),
                nn.SiLU(),
                nn.Conv2d(n, n, 3, padding=1),
                nn.BatchNorm2d(n),
                nn.SiLU(),
            ]
        )
        channels = n
    net = nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 21)
    ).to(D)
    opt = t.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    for it in range(1000):
        idx = t.randint(len(c), (64,), device=D)
        inp = x[idx]
        z = t.rand(64, 4, device=D)
        scale = z[:, 1] * 0.32 + 0.78
        mat = t.stack(
            [
                scale * t.sign(z[:, 0] - 0.5),
                0 * scale,
                (z[:, 2] - 0.5) * 0.35,
                0 * scale,
                scale,
                (z[:, 3] - 0.5) * 0.35,
            ],
            1,
        )
        crop = F.grid_sample(
            inp,
            F.affine_grid(mat.view(-1, 2, 3), inp.size(), align_corners=False),
            padding_mode="reflection",
            align_corners=False,
        )
        loss = F.cross_entropy(net(crop + t.randn_like(crop) * 0.055), c[idx] // 3)
        opt.param_groups[0]["lr"] = 0.002 * (1 - it / 1000) + 0.00005
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def score(net, x):
    b = F.avg_pool2d(x[:, None] / 127.5 - 1, 2)
    return t.cat([(net(p) + net(p.flip(3))).argmax(1) for p in b.split(128)])


def sheet(x, ids, name):
    photos = rgb(x, ids)
    out = Image.new("RGB", (8 * 128, 128 * (len(x) // 8)))
    for j, p in enumerate(photos):
        out.paste(p, (j % 8 * 128, j // 8 * 128))
    out.save(ROOT / (name + ".png"))


@t.no_grad()
def run(probe_net, names):
    pool, classes, _ = base.pool()
    _, _, held, keep = dataset()
    ref = features(t.cat([pool, pool.flip(2)]))
    ids = m.random_ids(100, 54173)
    y = t.tensor([i // 3 for i, _ in ids], device=D)
    clip = m.clip_model()
    results = dict(
        train=len(keep),
        n=len(ids),
        pool=len(pool),
        probe_held20=int(
            (
                score(probe_net, pool[held]) == t.tensor(classes[held] // 3, device=D)
            ).sum()
        ),
        models={},
    )
    for name in names:
        if name == "hybrid":
            fn = m.forward
        elif name == "model":
            fn = Integer(ROOT / "model.bin")
        else:
            export(ROOT / (name + ".pt"), ROOT / "eval.cache")
            fn = Integer(ROOT / "eval.cache")
        x = t.cat([fn(ids[j : j + 200]) for j in range(0, len(ids), 200)])
        a = t.tensor(classify(x, ids, clip), device=D)
        b = score(probe_net, x) == y
        f = features(x)
        near = 1 - (f @ ref.T).amax(1)
        far = near > 0.30
        by = {}
        for j, s in enumerate(m.scenes):
            sl = slice(j * 100, j * 100 + 100)
            within = 1 - f[sl] @ f[sl].T
            by[s] = dict(
                clip=int(a[sl].sum()),
                probe=int(b[sl].sum()),
                far=int(far[sl].sum()),
                packing100=m.count(within.cpu().numpy(), 0.30),
            )
        vals = dict(
            clip=int(a.sum()),
            probe=int(b.sum()),
            joint=int((a & b).sum()),
            far=int(far.sum()),
            far_joint=int((far & a & b).sum()),
            nearest=base.quant(near),
            packing100=sum(v["packing100"] for v in by.values()),
        )
        print(name, vals, by[6], flush=True)
        results["models"][name] = {**vals, "scenes": by}
        sel = [
            (m.scenes.index(s) * 100 + k)
            for s in [6, 3, 13, 18, 14, 4]
            for k in range(8)
        ]
        sheet(x[sel], [ids[i] for i in sel], name)
        (ROOT / "scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(probe(), sys.argv[1:] or ["hybrid", "trained", "refined", "diverse"])
