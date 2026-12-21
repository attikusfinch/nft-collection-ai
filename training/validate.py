"""Evaluate out-of-sample spatial conditions. The patch codec is shared."""

import measure as m
from measure import *


@t.no_grad()
def validate():
    ids = [(i, (k << 15) + 16512) for i, k in keys]
    ref = (training_images() + 1) * 127.5
    seen = split()[:, 0].bool()
    model, pre, text = clip_model()
    pal = json.loads(Path("palettes.json").read_text())
    scores = {}

    def check(tag, imgs, sample):
        inp = []
        for p, (i, s) in zip(imgs.byte().cpu().numpy(), sample):
            light = (s ^ (s >> 7) ^ (s >> 14)) & 3
            c = np.array(pal[i][light], dtype="u1").reshape(256, 3)
            inp.append(pre(Image.fromarray(c[p])))
        pred = t.cat(
            [
                (model.encode_image(batch.to(D), normalize=True) @ text.T).argmax(1)
                for batch in t.stack(inp).split(32)
            ]
        ).tolist()
        h = sum(scenes[p] == i // 3 for (i, s), p in zip(sample, pred))
        scores[tag] = dict(correct=h, total=len(inp))

    def grid(name, parts):
        stack = (
            t.stack(parts, dim=1).reshape(-1, 4 * len(parts), 128, 128).transpose(1, 2)
        )
        Image.fromarray(
            stack.reshape(-1, 512 * len(parts)).round().byte().cpu().numpy()
        ).save(name)

    test = [x for x, mask in zip(ids, seen.tolist()) if not mask]
    check("teacher", ref[~seen], test)
    compare = [ref[~seen]]
    for label, path in [("full", "student.bin"), ("held", "held.bin")]:
        m.model, m.book = load(path)
        y = forward(ids)
        compare.append(y[~seen])
        err = (y - ref).abs().mean((1, 2))
        check(label, y[~seen], test)
        scores[label].update(
            mae_seen=float(err[seen].mean()), mae_held=float(err[~seen].mean())
        )
    grid("holdout.png", compare)
    m.model, m.book = load()
    sample = random_ids(20, 1847)
    ft = t.cat([phi(b) for b in ref.split(128)])
    for blend in [0, 12, 24]:
        out = forward(sample, blend)
        tag = f"blend_{blend}"
        check(tag, out, sample)
        nearest = 1 - (phi(out) @ ft.T).amax(1)
        scores[tag].update(far=int((nearest > 0.30).sum()), nearest=quant(nearest))
    if Path("adversarial.bin").exists():
        m.model, m.book = load("adversarial.bin")
        out = forward(sample)
        check("gan", out, sample)
        nearest = 1 - (phi(out) @ ft.T).amax(1)
        scores["gan"].update(far=int((nearest > 0.30).sum()), nearest=quant(nearest))
        p = out[::5].reshape(-1, 8, 128, 128).transpose(1, 2).reshape(-1, 1024)
        Image.fromarray(p.byte().cpu().numpy()).save("gan.png")
    print(scores)
    Path("holdout.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    validate()
