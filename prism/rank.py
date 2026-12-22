"""Pick four reliable seeds per style and issue each style once per round."""

import json
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from render import ROOT, D, t, features, m, probe, score, hits, targets, models, render


def order(seed, feat, valid, face, err):
    slot = seed >> 15
    coat = np.repeat(np.arange(3), len(seed) // 3)
    key = coat * 16 + slot
    sim = (feat @ feat.T).clip(-1, 1)
    gap = np.ones(len(seed))
    used = np.zeros(len(seed), bool)
    counts = np.zeros(48, int)
    picked = [[] for _ in range(3)]
    for j in range(64):
        for c in [(j + i) % 3 for i in range(3)]:
            eligible = (coat == c) & ~used & (counts[key] == j // 16)
            merit = 0.14 * valid + 0.19 * face - 0.10 * err + np.minimum(gap, 0.55)
            if not eligible.any():
                raise RuntimeError("Not enough candidates")
            i = int(np.where(eligible, merit, -np.inf).argmax())
            used[i] = True
            counts[key[i]] += 1
            picked[c].append(int(seed[i]))
            gap = np.minimum(gap, 1 - sim[i])
    assert np.all(counts == 4)
    return picked


@t.no_grad()
def run(cnn, n=64, take=12):
    rng = np.random.default_rng(37129)
    nets = models()
    ref = targets()
    queue = []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as pool:
        for ix, scene in enumerate(m.scenes):
            seed = np.concatenate(
                [
                    rng.choice(32764, n, replace=False) + 4 + (k << 15)
                    for _ in range(3)
                    for k in range(16)
                ]
            )
            theme = scene * 3 + np.repeat(np.arange(3), 16 * n)
            x = render(nets, list(zip(theme, seed)))
            f = features(x).view(48, n, -1)
            err = (
                (
                    x.view(48, n, 128, 128)
                    - ref[3 * ix : 3 * ix + 3].reshape(48, 1, 128, 128)
                )
                .abs()
                .mean((2, 3))
            )
            norm = err / err.mean(1, keepdim=True)
            ok = (score(cnn, x) == scene).reshape(48, n)
            dist = 1 - (f @ f.transpose(1, 2)).mean(-1)
            valid = (norm <= 1.25) & (dist <= dist.quantile(0.93, dim=1, keepdim=True))
            best = t.ones_like(dist)
            ids = []
            for _ in range(take):
                i = (
                    best + 0.13 * ok.float() - 0.14 * norm + 0.5 * valid.float()
                ).argmax(1)
                ids.append(i + t.arange(48, device=D) * n)
                best = t.minimum(
                    best, 1 - (f * f[t.arange(48, device=D), i][:, None]).sum(2)
                )
                best.scatter_(1, i[:, None], -100)
            rows = t.stack(ids, 1).flatten()
            raw = x[rows].byte().cpu().numpy()
            face = np.concatenate(list(pool.map(hits, np.array_split(raw, 32))))
            queue.extend(
                order(
                    seed[rows.cpu().numpy()],
                    f.flatten(0, 1)[rows].cpu().numpy(),
                    ok.flatten()[rows].cpu().numpy(),
                    face,
                    norm.flatten()[rows].cpu().numpy(),
                )
            )
            print(scene, len(raw), int(face.sum()), flush=True)
    (ROOT / "queue.json").write_text(json.dumps(queue, indent=1))


if __name__ == "__main__":
    run(probe())
