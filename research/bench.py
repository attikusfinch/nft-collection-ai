"""Paired test against the published generator on the same prompts and seeds."""

import json
from pathlib import Path
import numpy as np
import torch as t
from PIL import Image
from compose import (
    spec,
    visibility,
    ROOT,
    D,
    train,
    controls,
    materials,
    reserved,
    compose,
    keys,
)
import measure as m

original = train.table
pal = {
    i: np.array(p, dtype="u1").reshape(4, 256, 3)
    for i, p in enumerate(json.loads(Path("palettes.json").read_text()))
    if i in m.themes
}


def switch(candidate):
    m.spec = spec if candidate else train.spec
    train.table = m.table = controls() if candidate else original
    m.model, m.book = m.load(ROOT / "candidate.bin" if candidate else "student.bin")


def rgb(x, ids):
    return [
        Image.fromarray(pal[i][(s ^ (s >> 7) ^ (s >> 14)) & 3][y])
        for y, (i, s) in zip(x.byte().cpu().numpy(), ids)
    ]


def features(x):
    return t.cat([m.phi(b) for b in x.split(160)])


def grid(images, width, name):
    panel = Image.new("RGB", (width * 128, 128 * (len(images) // width)))
    for i, p in enumerate(images):
        panel.paste(p, (128 * (i % width), 128 * (i // width)))
    panel.save(ROOT / name)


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


def matched(ids):
    r = t.tensor([((i - 3 * (i >= 18)) * 16 + (s >> 15)) for i, s in ids], device=D)
    b = t.tensor([(s >> 5) & 7 for i, s in ids], device=D)
    return r, b


def holdout(material, clip):
    src, alpha, bg, _ = material
    ids = [(i, (k << 15) + (8 << 8) + 32 * j + 16) for i, k in keys for j in range(8)]
    r, b = matched(ids)
    hidden = reserved(r, b)
    assert hidden.sum().item() == 1920
    traces = []
    for sample in range(0, len(ids), 480):
        sl = slice(sample, sample + 480)
        gen = m.forward(ids[sl])
        target = compose(src, alpha, bg, r[sl], b[sl])
        a = visibility(alpha[r[sl]])
        # Undo the supervised brightness ramp for the board's fixed light.
        gradient = t.linspace(-1, 1, 32, device=D).repeat_interleave(4) * (0.13 * 127.5)
        pred = (gen - gradient).clamp(0, 255)
        err = (pred - target).abs()
        # Compare with every clean setting in visible background pixels.
        dist = ((pred[:, None] - bg[r[sl] // 48]).abs() * (1 - a[:, None])).sum((2, 3))
        margin = (1 - a).mean((1, 2)) > 0.1
        traces.append(
            t.stack(
                [
                    err.mean((1, 2)),
                    (err * a).sum((1, 2)) / a.sum((1, 2)),
                    (dist.argmin(1) == b[sl]).float(),
                    margin.float(),
                ],
                1,
            )
        )
    z = t.cat(traces)
    result = {}
    for key, mask in [("seen", ~hidden), ("held", hidden)]:
        test = z[mask]
        valid = test[:, 3].bool()
        result[key] = dict(
            n=len(test),
            mae=float(test[:, 0].mean()),
            subject_mae=float(test[:, 1].mean()),
            visible=int(valid.sum()),
            setting_top1=int(test[valid, 2].sum()),
        )
    sample = [item for item, ok in zip(ids, hidden.tolist()) if ok]
    subset = [
        sample[j]
        for j in np.random.default_rng(4201).choice(len(sample), 400, replace=False)
    ]
    result["held"]["clip400"] = int(classify(m.forward(subset), subset, clip).sum())
    return result


def census(src, alpha, ref):
    ids = m.random_ids(2000)
    report = {}
    for ix, s in enumerate(m.scenes):
        sample = ids[ix * 2000 : ix * 2000 + 2000]
        r, _ = matched(sample)
        x = m.forward(sample)
        f = features(x)
        d = (1 - f @ f.T).cpu().numpy()
        nearest = 1 - (f @ ref.T).amax(1)
        # Cut away the background before comparing to the original kitten.
        a = alpha[r]
        fg = features(t.lerp(t.full_like(x, 127), x, a))
        subject = 1 - (fg * features(t.lerp(t.full_like(x, 127), src[r], a))).sum(1)
        g = t.cat((x.diff(dim=2), x.transpose(1, 2).diff(dim=2))).abs().mean((0, 1))
        step = t.arange(1, 128, device=D) % 4
        report[s] = dict(
            packing=m.count(d, 0.30),
            far=int((nearest > 0.30).sum()),
            nearest=m.quant(nearest),
            subject=m.quant(subject),
            subject_far=int((subject > 0.30).sum()),
            seam=float(g[step == 0].mean() / g[step == 2].mean()),
        )
    return report


@t.no_grad()
def run():
    data = materials()
    src, alpha, _, _ = data
    alpha = alpha.clone()
    alpha[alpha.sum((1, 2)) == 0] = 1
    ref = features(src)
    full = features(train.pool()[0])
    clip = m.clip_model()
    ids = m.random_ids(20, 1847)
    panels = []
    info = {}
    for name in ("hybrid", "factor"):
        switch(name == "factor")
        x = m.forward(ids)
        panels.append(rgb(x, ids))
        hit = classify(x, ids, clip)
        dist = 1 - (features(x) @ full.T).amax(1)
        res = dict(
            clip=int(hit.sum()),
            by_scene=hit.reshape(20, 20).sum(1).tolist(),
            novel_and_recognized=int((hit & (dist > 0.30).cpu().numpy()).sum()),
            nearest_all=m.quant(dist),
        )
        if name == "factor":
            res["pairs"] = holdout(data, clip)
        print(name, res, flush=True)
        scenes = census(src, alpha, ref)
        res.update(
            packing=sum(v["packing"] for v in scenes.values()),
            far=sum(v["far"] for v in scenes.values()),
            subject_far=sum(v["subject_far"] for v in scenes.values()),
            seam=float(np.mean([v["seam"] for v in scenes.values()])),
            scenes=scenes,
        )
        print(
            name,
            res["packing"],
            res["far"],
            res["subject_far"],
            res["seam"],
            flush=True,
        )
        info[name] = res
    grid(
        [p[j] for i in range(20) for j in range(i * 20, i * 20 + 4) for p in panels],
        8,
        "pairs.png",
    )
    Path(ROOT / "metrics.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
