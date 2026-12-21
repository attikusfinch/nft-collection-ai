"""Offline selection of candidate inputs for the unchanged Spectrum filtered model."""

from pathlib import Path
import sys
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "spectrum"))
from compare_more import Focus, D, t, m, features, json, ROOT  # noqa: E402
from guard import hits, probe, score  # noqa: E402

MASK = np.array(json.loads((ROOT / "guard.json").read_text())["mask"])


def networks():
    return [Focus(ROOT.parent / "focus/model.bin"), Focus(ROOT / "model.bin")]


def render(nets, theta, seed):
    use = MASK[theta - 3 * (theta >= 18), seed >> 16] & (seed >> 15)
    out = t.empty((len(seed), 128, 128), device=D)
    for j in range(2):
        idx = np.flatnonzero(use == j)
        for k in range(0, len(idx), 768):
            positions = idx[k : k + 768]
            ids = list(zip(theta[positions].tolist(), seed[positions].tolist()))
            out[positions] = nets[j](ids).float()
    return out


@t.no_grad()
def sample(cnn, n=192, short=24):
    rng = np.random.default_rng(713)
    nets = networks()
    cv2.setNumThreads(1)
    results = []
    for scene in m.scenes:
        parts = []
        for coat in range(3):
            seed = np.concatenate(
                [rng.choice(32764, n, replace=False) + 4 + (k << 15) for k in range(16)]
            )
            x = render(nets, np.full(len(seed), scene * 3 + coat), seed)
            f = features(x).view(16, n, -1)
            feat = f.flatten(0, 1)
            same = (f @ f.transpose(1, 2)).mean(-1)
            # Avoid the extreme tail of distorted or unrecognizable examples.
            dist = (1 - same).cpu().numpy()
            ok = (score(cnn, x) == scene).cpu().numpy().reshape(16, n)
            chosen = []
            for k in range(16):
                cutoff = np.quantile(dist[k], 0.94)
                candidates = np.flatnonzero((dist[k] <= cutoff) & ok[k])
                if len(candidates) < short:
                    candidates = np.flatnonzero(dist[k] <= cutoff)
                # Spread the shortlist around the center of each slot.
                v = feat[k * n + candidates].cpu().numpy()
                ix = np.argmin(dist[k, candidates])
                best = np.ones(len(v))
                for _ in range(short):
                    chosen.append(k * n + candidates[ix])
                    best = np.minimum(best, 1 - v @ v[ix])
                    best[ix] = -1
                    ix = best.argmax()
            parts.append(
                (
                    seed[chosen],
                    feat[chosen].cpu().numpy(),
                    ok.reshape(-1)[chosen],
                    x[chosen].byte().cpu().numpy(),
                )
            )
        seeds, f, ok, frames = [np.concatenate(v) for v in zip(*parts)]
        with ThreadPoolExecutor(10) as pool:
            face = np.concatenate(list(pool.map(hits, np.array_split(frames, 40))))
        results.append((seeds, f, ok, face))
        print(scene, len(seeds), int(face.sum()), flush=True)
    np.savez(
        HERE / "pool.npz",
        **{
            k: np.stack(v)
            for k, v in zip(["seed", "feat", "ok", "face"], zip(*results))
        },
    )


if __name__ == "__main__":
    sample(probe())
