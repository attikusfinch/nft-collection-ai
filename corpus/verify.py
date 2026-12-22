"""Check an exported snapshot against the receipts and the original RGB files."""

import json
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from config import OUTPUT, THEMES
from generate import sample
from score import read
from curation import luma, atomic, reject


def faces(batch):
    # Same grayscale detector and settings as spectrum/guard.py.
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    )
    return [
        bool(len(face.detectMultiScale(x, 1.05, 3, minSize=(24, 24)))) for x in batch
    ]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder=OUTPUT):
    with np.load(folder / "pool.npz", allow_pickle=False) as src:
        x, ids, seeds, names, held = (
            src[k] for k in ("x", "ids", "seeds", "names", "held")
        )
    rows = {
        s["seed"]: s
        for f in sorted((folder / "rounds").glob("*.json"))
        for s in json.loads(f.read_text())
        if not s["reject"]
    }
    n = len(x)
    require(x.shape == (n, 128, 128) and x.dtype == np.uint8, "pixel layout")
    require(held.dtype == bool and ids.dtype == np.int32, "field types")
    require(list(rows)[:n] == seeds.tolist(), "seed order")
    require(len(set(names)) == len(set(seeds)) == n, "duplicate IDs")
    require(set(ids) <= set(THEMES), "theme range")
    seen = set()
    for a, t, k, name in zip(x, ids, seeds, names, strict=True):
        row = rows[k]
        require(
            all(
                row[key] == value for key, value in sample(int(t), row["round"]).items()
            ),
            "schedule",
        )
        require(name == f"klein-{t}-{k}.rgb", "name")
        require(reject(row) is None and np.array_equal(a, luma(read(row))), "mismatch")
        pair = min(hashlib.sha256(pic.tobytes()).digest() for pic in (a, a[:, ::-1]))
        require(pair not in seen, "exact or mirrored duplicate")
        seen.add(pair)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        hits = np.concatenate(list(pool.map(faces, np.array_split(x, 32)))).astype(bool)
    counts = Counter(ids.tolist())
    for t in THEMES:
        require(int(held[ids == t].sum()) == counts[t] // 10, "holdout quota")
    report = dict(
        images=n,
        themes=len(counts),
        min_per_theme=min(counts.values()),
        max_per_theme=max(counts.values()),
        held=int(held.sum()),
        unique_including_mirrors=len(seen),
        spectrum_face_hits=int(hits.sum()),
        lunar=dict(n=int((ids // 3 == 3).sum()), hits=int(hits[ids // 3 == 3].sum())),
    )
    atomic(folder / "verified.json", report)
    print(report)


if __name__ == "__main__":
    verify()
