"""Same seeds, lighting, palettes and classifiers. Check nearest matches on the whole pool."""

from face import (
    HERE,
    PREV,
    t,
    D,
    base,
    json,
    F,
    Focus,
    Integer32,
    indices,
    roi,
    routing,
)
from learn import smooth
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
    data = json.loads((PREV / "references.json").read_text())
    key = t.tensor(
        [
            [theme - 3 * int(theme >= 18), 2 * ((seed >> 16) & 3) + (seed >> 18)]
            for theme, seed in ids
        ],
        device=D,
    )
    box = t.tensor(data["boxes"], device=D)[key[:, 0], key[:, 1]]
    source = raw[t.tensor(data["ids"], device=D)[key[:, 0], key[:, 1]]]
    valid = box[:, 2] > 0
    a, b, w, h = box[valid].float()[:, :, None, None].unbind(1)
    y, x = t.meshgrid(*[t.arange(128, device=D)] * 2, indexing="ij")
    mask = ((x - a - w * 0.5) ** 2 + (y - b - h * 0.5) ** 2) < (0.5 * w) ** 2

    def grad(x):
        return (x - smooth(x, 5))[valid] * mask

    target = grad(source)

    def detail(x):
        fine = grad(x)
        return dict(
            n=int(valid.sum()),
            correlation=float(
                F.cosine_similarity(fine.flatten(1), target.flatten(1)).mean()
            ),
            contrast=float(fine.abs().sum() / mask.sum()),
            target_contrast=float(target.abs().sum() / mask.sum()),
            mae=float((fine - target).abs().sum() / mask.sum()),
        )

    samples = [
        m.scenes.index(s) * 100 + j
        for s in [7, 6, 3, 14, 13, 18, 17, 20]
        for j in range(4)
    ]
    sheet = Image.new("RGB", (1536, 1024))
    for k, (name, fn) in enumerate(
        [
            ("portrait", Integer(PREV / "model.bin", both_styles=True)),
            ("detail", Integer32(HERE.parent / "detail/model.bin", both_styles=True)),
            ("focus", Focus(HERE / "model.bin")),
        ]
    ):
        x = predict(fn, ids)
        images = rgb(x[samples], [ids[j] for j in samples])
        for j, im in enumerate(images):
            sheet.paste(im, (128 * (3 * (j % 4) + k), 128 * (j // 4)))
        if k == 2:
            sheet.save(HERE / "pairs.png")
        match = t.tensor(classify(x, ids, clip), device=D)
        ok = score(cnn, x) == cls
        f = features(x)
        nearest = 1 - (f @ feat.T).amax(1)
        result = dict(
            n=len(ids),
            **details(x),
            faces=detail(x),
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
    assert name == "focus"
    plain = Integer(HERE / "model.bin", both_styles=True)
    base_pixels = predict(plain, ids)
    delta = x - base_pixels
    crops = roi(routing()[indices(ids)])
    small = F.avg_pool2d(delta[:, None], 4)
    decoded = delta[crops]
    delta[crops] = 0
    assert not t.count_nonzero(delta)
    blind = predict(Focus(HERE / "model.bin", ablate=True), ids)
    ctrl = dict(
        whole_frame_lowpass_mae=float(small.abs().mean()),
        unchanged_outside=True,
        patch_mae=float(decoded.abs().mean()),
        plain=detail(base_pixels),
        neutral_codes=detail(blind),
        full=detail(x),
        neutral_mae=float((blind - base_pixels)[crops].abs().mean()),
    )
    print("controls", ctrl, flush=True)
    (HERE / "controls.json").write_text(json.dumps(ctrl, indent=2))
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
