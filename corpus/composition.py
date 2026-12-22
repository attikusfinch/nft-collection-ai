"""Near-framing diagnostic from variety/benchmark.py, on exported luminance."""

import json
import numpy as np
from config import OUTPUT, THEMES
from curation import atomic


def patches(images):
    """Center crop correlations under mirror and shifts of one 8px block."""
    z = images.reshape(-1, 16, 8, 16, 8).mean(axis=(2, 4), dtype=np.float32)

    def norm(p):
        v = p.reshape(len(z), -1)
        v = v - v.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

    core = norm(z[:, 2:14, 2:14])
    variants = []
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            patch = z[:, i : i + 12, j : j + 12]
            for p in (patch, patch[:, :, ::-1]):
                variants.append(np.ascontiguousarray(norm(p)))
    return np.ascontiguousarray(core), variants


def aligned_similarity(images):
    core, variants = patches(images)
    sim = np.zeros((len(core), len(core)), np.float32)
    for v in variants:
        np.maximum(sim, core @ v.T, out=sim)
    return np.maximum(sim, sim.T)


def measure(x, ids):
    scenes = {}
    for first in THEMES[::3]:
        group = x[ids // 3 == first // 3]
        if not len(group):
            continue
        sim = aligned_similarity(group)
        close = np.triu(sim > 0.9, k=1)
        # Greedy separated subset. Not the number of anatomical poses.
        keep = []
        for i in range(len(group)):
            if not keep or not np.any(sim[i, keep] > 0.9):
                keep.append(i)
        scenes[first // 3] = dict(
            n=len(group), close_pairs=int(close.sum()), separated=len(keep)
        )
    return dict(
        images=len(x),
        close_pairs=sum(s["close_pairs"] for s in scenes.values()),
        separated=sum(s["separated"] for s in scenes.values()),
        scenes=scenes,
    )


if __name__ == "__main__":
    with np.load(OUTPUT / "pool.npz") as f:
        report = measure(f["x"], f["ids"])
    atomic(OUTPUT / "composition.json", report)
    print(json.dumps(report))
