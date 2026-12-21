"""Same seeds, lighting, palettes and classifiers. Check nearest matches on the whole pool."""

from prepare import HERE, OLD, t, D, base, json
from compare import (
    Integer,
    m,
    probe,
    score,
    classify,
    features,
    details,
    pack,
    predict,
    rgb,
)
from pattern import measure
from PIL import Image


@t.no_grad()
def run(cnn):
    raw, classes, _ = base.pool()
    feat = features(t.cat([raw, raw.flip(2)]))
    clip = base.clip_model()
    ids = m.random_ids(100, 54173)
    cls = t.tensor([i // 3 for i, s in ids], device=D)
    results = {}
    samples = [
        m.scenes.index(s) * 100 + j
        for s in [7, 6, 3, 14, 13, 18, 17, 20]
        for j in range(4)
    ]
    sheet = Image.new("RGB", (1024, 1024))
    for k, (name, fn) in enumerate(
        [
            ("posture", Integer(OLD / "model.bin")),
            ("portrait", Integer(HERE / "model.bin", both_styles=True)),
        ]
    ):
        x = predict(fn, ids)
        images = rgb(x[samples], [ids[j] for j in samples])
        for j, im in enumerate(images):
            sheet.paste(im, (128 * (2 * (j % 4) + k), 128 * (j // 4)))
        if k:
            sheet.save(HERE / "pairs.png")
        match = t.tensor(classify(x, ids, clip), device=D)
        ok = score(cnn, x) == cls
        f = features(x)
        nearest = 1 - (f @ feat.T).amax(1)
        result = dict(
            n=len(ids),
            **details(x),
            clip=int(match.sum()),
            probe=int(ok.sum()),
            joint=int((match & ok).sum()),
            pattern=measure(x),
            far=int((nearest > 0.30).sum()),
            nearest=base.quant(nearest),
            packing100=sum(pack(v) for v in f.split(100)),
        )
        print(name, result, flush=True)
        result["by_scene"] = {s: int((match & ok)[cls == s].sum()) for s in m.scenes}
        results[name] = result
        (HERE / "scores.json").write_text(json.dumps(results, indent=2))
    large = m.random_ids(2000)
    counts = {}
    for j, s in enumerate(m.scenes):
        x = predict(fn, large[2000 * j : 2000 * (j + 1)])
        counts[s] = pack(features(x))
    print("packing", sum(counts.values()), counts, flush=True)
    (HERE / "census.json").write_text(
        json.dumps(
            dict(n=len(large), packing=sum(counts.values()), by_scene=counts), indent=2
        )
    )


if __name__ == "__main__":
    run(probe())
