"""A/B on identical seeds. Composition counts use the existing greedy feature threshold."""

from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "focus"))
from face import Focus, t, D, base, json, predict  # noqa: E402
from compare import features, details, pack, rgb, probe, score, classify, m  # noqa: E402


def write(name, obj):
    (ROOT / name).write_text(json.dumps(obj, indent=2) + "\n")


@t.no_grad()
def run(cnn=None, guard=False):
    prefix = "safe-" if guard else ""
    mask = (
        json.loads((ROOT / "guard.json").read_text())["mask"]
        if guard
        else [[1] * 8] * 60
    )
    old = Focus(ROOT.parent / "focus/model.bin")
    new = Focus(ROOT / "model.bin")

    def render(ids):
        a = predict(old, ids)
        b = a.clone()
        ix = [
            i
            for i, (th, s) in enumerate(ids)
            if s & 32768 and mask[th - 3 * (th >= 18)][s >> 16]
        ]
        if ix:
            b[ix] = predict(new, [ids[j] for j in ix])
        return a, b

    if cnn is None:
        keys = json.loads((ROOT / "keys.json").read_text())
        a, b = render(keys)
        prev = ROOT.parent / "compact/sandbox/expected.bin"
        encoded = a.byte().cpu().numpy().tobytes()
        if prev.exists():
            assert encoded == prev.read_bytes()
        else:
            prev.write_bytes(encoded)
        b.byte().cpu().numpy().tofile(ROOT / (prefix + "expected.bin"))
        layers = [g * h * (d + 1) for g, (d, h) in zip(new.banks, new.shapes)]
        weights = 4 * sum(layers) + 63 * 32 + 2 * (9344 + 276480)
        print(layers, weights)
        write(
            "parameters.json",
            dict(
                layers_per_branch=layers,
                branches=4,
                shared_embeddings=63 * 32,
                face_networks=2 * 9344,
                local_codes=2 * 276480,
                total=weights,
            ),
        )
        return
    raw, _, _ = base.pool()
    feat = features(t.cat([raw, raw.flip(2)]))
    clip = base.clip_model()
    ids = m.random_ids(100, 54173)
    cls = t.tensor([i // 3 for i, s in ids], device=D)
    names = ["compact", "spectrum"]
    results = {}
    sheet = Image.new("RGB", (1024, 1024))
    samples = []
    for scene in [6, 3, 7, 13, 14, 17, 18, 20]:
        samples.extend(
            [i for i, (th, s) in enumerate(ids) if th // 3 == scene and s & 32768][:4]
        )
    for k, x in enumerate(render(ids)):
        for j, im in enumerate(rgb(x[samples], [ids[j] for j in samples])):
            sheet.paste(im, (128 * (2 * (j % 4) + k), 128 * (j // 4)))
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
            far=int((nearest > 0.30).sum()),
            nearest=base.quant(nearest),
        )
        print(names[k], result, flush=True)
        result["by_scene"] = {s: int((match & ok)[cls == s].sum()) for s in m.scenes}
        results[names[k]] = result
    sheet.save(ROOT / (prefix + "pairs.png"))
    write(prefix + "scores.json", results)
    large = m.random_ids(2000)
    counts = {name: {} for name in names}
    for j, s in enumerate(m.scenes):
        for name, x in zip(names, render(large[2000 * j : 2000 * (j + 1)])):
            counts[name][s] = pack(features(x))
        print(s, *[counts[name][s] for name in names], flush=True)
    write(
        prefix + "census.json",
        {
            name: dict(n=len(large), packing=sum(by.values()), by_scene=by)
            for name, by in counts.items()
        },
    )


if __name__ == "__main__":
    run(None if sys.argv[1] == "export" else probe(), "--safe" in sys.argv)