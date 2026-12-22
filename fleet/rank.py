"""Choose the second generator's seeds against the existing Variety images."""

from pathlib import Path
import sys
import json
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
V = ROOT.parent / "variety"
sys.path.insert(1, str(V))
from select_seeds import Focus, t, features, networks, render, probe, score, hits, m  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def prior(nets, s):
    q = read(V / "queue.json")
    a = 3 * (s - int(s > 5))
    seeds = np.array(q[a : a + 3])
    theta = 3 * s + np.arange(3).repeat(64)
    return render(nets, theta, seeds.ravel())


def order(seeds, f, cls, face, prev):
    # A Compact decoder has eight styles. Two slot numbers share one style.
    coat = np.arange(len(seeds)) // (len(seeds) // 3)
    slot = seeds >> 15
    key = 16 * coat + slot
    family = key // 2
    count = np.zeros(48, dtype=int)
    last = np.full(24, -100)
    sim = f @ f.T
    available = np.ones(len(seeds), bool)
    cross = f @ prev.T
    nearest = np.ones(len(f))
    rows = [[], [], []]
    for j in range(64):
        if j % 4 == 0:
            r = cross.reshape(len(f), 3, 64)[:, :, j : j + 4].max((1, 2))
            nearest = np.minimum(nearest, 1 - r)
        for k in range(3):
            c = (j + k) % 3
            valid = (coat == c) & available & (count[key] < 4)
            if j < 8:
                valid &= last[family] < 0
            gain = nearest.clip(0, 0.53) + 0.18 * cls + 0.12 * face - 0.009 * count[key]
            gain -= 0.28 * np.maximum(0, 2 - (j // 4 - last[family]))
            assert valid.any()
            idx = np.where(valid, gain, -np.inf).argmax()
            rows[c].append(int(seeds[idx]))
            count[key[idx]] += 1
            available[idx] = False
            last[family[idx]] = j // 4
            nearest = np.minimum(nearest, 1 - sim[idx])
    assert np.all(count == 4)
    return rows


@t.no_grad()
def run(cnn):
    nets = networks()
    new = Focus(ROOT / "model.bin")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(52843)
    rows = []
    for s in m.scenes:
        ref = features(prior(nets, s)).cpu().numpy()
        candidates = []
        n = 96
        for coat in range(3):
            seeds = np.concatenate(
                [rng.choice(32764, n, replace=False) + 4 + (k << 15) for k in range(16)]
            )
            ids = [(3 * s + coat, int(r)) for r in seeds]
            x = t.cat([new(ids[i : i + 512]) for i in range(0, len(ids), 512)])
            f = features(x).cpu().numpy()
            good = (score(cnn, x) == s).cpu().numpy()
            choose = []
            for k in range(16):
                idx = np.arange(k * n, (k + 1) * n)
                a = f[idx] @ f[idx].T
                dist = 1 - a.mean(1)
                valid = dist <= np.quantile(dist, 0.94)
                best = np.ones(n)
                for _ in range(16):
                    q = best + 0.19 * good[idx] - 0.22 * dist
                    i = np.where(valid, q, -np.inf).argmax()
                    choose.append(idx[i])
                    best = np.minimum(best, 1 - a[i])
                    valid[i] = False
            candidates.append(
                (seeds[choose], f[choose], good[choose], x[choose].byte().cpu().numpy())
            )
        seed, f, ok, images = [np.concatenate(parts) for parts in zip(*candidates)]
        with ThreadPoolExecutor(10) as pool:
            face = np.concatenate(list(pool.map(hits, np.array_split(images, 30))))
        rows.extend(order(seed, f, ok, face, ref))
        print("Scene", s, int(face.sum()), int(ok.sum()), flush=True)
    (ROOT / "queue.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run(probe())
