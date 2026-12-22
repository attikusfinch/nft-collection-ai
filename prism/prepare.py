"""Distinct references per theme, selected exclusively from the strict training split."""

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
HERE = ROOT
OLD = ROOT.parent / "posture"
sys.path.insert(1, str(ROOT.parent / "corpus"))
from config import OUTPUT, THEMES  # noqa: E402
from composition import aligned_similarity  # noqa: E402

sys.path.insert(1, str(OLD))
from data import t, D, base, show  # noqa: E402,F401
from planner import Generator  # noqa: E402,F401
import torch.nn.functional as F  # noqa: E402,F401

sys.path.insert(0, str(OLD))


def training_pool():
    with np.load(OUTPUT / "train.npz") as f:
        assert not f["held"].any()
        return t.tensor(f["x"], device=D).float(), f["ids"], f["names"]


def run():
    with np.load(OUTPUT / "train.npz") as f:
        x, ids, seeds = f["x"], f["ids"], f["seeds"]
        assert not f["held"].any() and len(set(seeds)) == len(x)
    with np.load(OUTPUT / "held.npz") as f:
        assert f["held"].all() and set(f["seeds"]).isdisjoint(seeds)
    meta = {
        s["seed"]: s
        for p in sorted((OUTPUT / "rounds").glob("*.json"))
        for s in json.loads(p.read_text())
        if not s["reject"]
    }
    assert THEMES == list(base.themes)
    rect = np.array([meta[k]["box"] for k in seeds])
    result = []
    for theme in THEMES:
        idx = np.flatnonzero(ids == theme)
        sim = aligned_similarity(x[idx])
        q = np.array(
            [
                meta[k]["quality"] * 0.13
                + min(meta[k]["scene"], 0.065) * 2.0
                + min(meta[k]["cat"], 0.10) * 0.65
                + min(meta[k]["coat"], 0.04) * 0.6
                for k in seeds[idx]
            ]
        )
        a, b, w, h = rect[idx].T
        q += 0.16 * np.minimum(w / 60, 1) - 0.08 * np.maximum((w - 84) / 20, 0)
        q -= 0.02 * ((abs(a + w / 2 - 64) + abs(b + h / 2 - 62)) / 30)
        chosen = []
        for j in range(16):
            score = q.copy()
            if chosen:
                near = sim[:, chosen].max(1)
                score -= 0.115 * near + 0.37 * np.maximum(near - 0.56, 0)
                score[chosen] = -np.inf
            chosen.append(int(score.argmax()))
        result.append(idx[chosen])
    chosen = np.array(result)
    assert len(set(chosen.ravel())) == 960
    for j, name in enumerate(("a", "b")):
        ix = chosen[:, j::2]
        dest = ROOT / name
        dest.mkdir(exist_ok=True)
        (dest / "references.json").write_text(
            json.dumps(
                dict(ids=ix.tolist(), boxes=rect[ix].tolist(), seeds=seeds[ix].tolist())
            )
        )
        panel = x[ix[::3]].transpose(0, 2, 1, 3).reshape(20 * 128, 8 * 128)
        Image.fromarray(panel).save(dest / "references.png")
    print(
        "train",
        len(x),
        "selected",
        chosen.size,
        "face size",
        np.median(rect[chosen, 2]),
    )


if __name__ == "__main__":
    run()
