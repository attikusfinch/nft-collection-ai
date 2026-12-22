"""Fit four luminance palettes per theme using RGB training pixels only."""

from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "corpus"))
from config import OUTPUT, THEMES  # noqa: E402
from generate import path  # noqa: E402


def pixels(labels, seeds):
    return np.stack(
        [
            np.frombuffer(path(dict(theme=t, seed=s)).read_bytes(), np.uint8).reshape(
                128, 128, 3
            )
            for t, s in zip(labels, seeds, strict=True)
        ]
    )


def fit(rgb, y):
    # Each image votes on the conditional RGB means. Smooth over nearby gray bins.
    features = rgb.astype(float) - y[..., None]
    hue = features.mean(axis=(1, 2))
    temperature = hue[:, 0] - hue[:, 2]
    chroma = np.abs(features).mean(axis=(1, 2, 3))
    v = np.arange(256)
    weights = np.exp(-0.5 * ((v[:, None] - v) / 6.0) ** 2)
    hist = np.stack(
        [
            np.stack(
                [
                    np.bincount(a.ravel(), weights=b[..., k].ravel(), minlength=256)
                    for k in range(3)
                ],
                1,
            )
            for a, b in zip(y, features)
        ]
    )
    freq = np.stack([np.bincount(a.ravel(), minlength=256) for a in y])

    def mean(idx):
        return (weights @ hist[idx].sum(0)) / (weights @ freq[idx].sum(0))[
            :, None
        ].clip(1)

    avg = mean(slice(None))
    order = temperature.argsort()
    q = len(order) // 4
    maps = []
    for j, ix in enumerate([order, order[:q], order[-q:], chroma.argsort()[-q:]]):
        shift = 0.35 * avg + 0.65 * mean(ix)
        # Maintain recognizable light, dark and orange coats with a gentle shadow lift.
        lift = [4, 7, 2, 0][j] * np.sin(np.pi * v / 255)
        tone = v + lift
        colors = shift * 1.23 + tone[:, None]
        maps.append(np.clip(np.rint(colors), 0, 255).astype("u1"))
    return np.stack(maps)


def run():
    pal = [None] * 63
    with np.load(OUTPUT / "train.npz") as f:
        assert not f["held"].any()
        x, ids, seeds = f["x"], f["ids"], f["seeds"]
    for t in THEMES:
        k = ids == t
        a = pixels(ids[k], seeds[k])
        pal[t] = fit(a, x[k]).reshape(-1).tolist()
        print(t, len(a), flush=True)
    old = json.loads((ROOT.parent / "palettes.json").read_text())
    with np.load(OUTPUT / "held.npz") as f:
        assert f["held"].all()
        x, ids, seeds = f["x"], f["ids"], f["seeds"]
    gold = pixels(ids, seeds)

    def test(table):
        error = np.zeros(4)
        for t in THEMES:
            ix = ids == t
            ramp = np.asarray(table[t], dtype="f").reshape(4, 256, 3)
            error += np.abs(ramp[:, x[ix]] - gold[ix]).mean((2, 3, 4)).sum(1)
        return (error / len(x)).round(4).tolist()

    result = dict(n=len(x), old=test(old), new=test(pal))
    print(result, flush=True)
    (ROOT / "colors.json").write_text(json.dumps(result, indent=2))
    (ROOT / "palettes.json").write_text(json.dumps(pal, separators=(",", ":")))
    keys = [
        (s * 3 + c, i)
        for i, s in enumerate([3, 6, 7, 13, 14, 17, 18])
        for c in range(3)
    ]
    with np.load(OUTPUT / "train.npz") as f:
        refs = np.asarray(json.loads((ROOT / "a/references.json").read_text())["ids"])
        selected = f["x"][refs[:, 0]]
    board = Image.new("RGB", (768, 896))
    for t, i in keys:
        for j, table in enumerate([old, pal]):
            a = np.asarray(table[t], dtype="u1").reshape(4, 256, 3)[(i + t) % 4][
                selected[THEMES.index(t)]
            ]
            board.paste(Image.fromarray(a), (128 * (t % 3 * 2 + j), 128 * i))
    board.save(ROOT / "colors.png")


if __name__ == "__main__":
    run()
