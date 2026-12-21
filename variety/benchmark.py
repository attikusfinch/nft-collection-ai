"""Compare multiple draws of the old deck with the filtered queue on identical weights."""

import numpy as np
import cv2
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from select_seeds import (
    HERE,
    ROOT,
    t,
    features,
    json,
    networks,
    render,
    hits,
    m,
    probe,
    score,
)


def distances(x):
    f = features(x)
    basic = 1 - f @ f.T

    # Independent check on cropped blurred luminance: ignore color, brightness,
    # mirroring and small shifts. Use a symmetric maximum over both directions.
    def norm(a):
        a = a.flatten(1)
        return F.normalize(a - a.mean(1, keepdim=True))

    z = F.avg_pool2d(x[:, None], 8)[:, 0]
    core = norm(z[:, 2:14, 2:14])
    comp = []
    for y in [1, 2, 3]:
        for k in [1, 2, 3]:
            patch = z[:, y : y + 12, k : k + 12]
            comp.extend([norm(patch), norm(patch.flip(2))])
    sim = (core @ t.cat(comp).T).view(len(x), len(comp), len(x)).amax(1)
    return basic.cpu().numpy(), (1 - t.maximum(sim, sim.T)).cpu().numpy()


def metrics(a, b):
    out = {}
    for n in [12, 24, 36, 48, 96, 192]:
        i, j = np.triu_indices(n, 1)
        d = a[i, j]
        distinct = m.count(a[:n, :n], 0.30)
        out[str(n)] = [
            distinct,
            int((d < 0.15).sum()),
            float(d.min()),
            int((b[i, j] < 0.1).sum()),
        ]
    return out


def closest(a):
    i, j = np.triu_indices(48, 1)
    r = a[i, j].argmin()
    return [int(i[r]), int(j[r])]


@t.no_grad()
def run(cnn):
    cv2.setNumThreads(1)
    nets = networks()
    trials = json.loads((HERE / "trials.json").read_text())
    baseline = json.loads((ROOT / "draws.json").read_text())["ids"]
    out = {}
    vis = {}
    rng = np.random.default_rng(7791)
    pirate = json.loads((HERE / "contract.json").read_text())["history"]
    single = [[], []]
    xs = [[], []]
    labels = []
    for s in m.scenes:
        d = trials[str(s)]
        old = [row[:2] for row in baseline if row[0] // 3 == s][:192]
        actual = [p[:2] for p in pirate[:192]] if s == 6 else d["ids"]
        assert all(
            sorted(actual[i : i + 12]) == sorted(d["ids"][i : i + 12])
            for i in range(0, 192, 12)
        )
        sets = [old, actual, *d["prev"]]
        th, seed = np.array(sets).reshape(-1, 2).T
        xx = render(nets, th, seed)
        pairs = []
        stats = []
        for i, x in enumerate(xx.split(192)):
            a, b = distances(x)
            stats.append(metrics(a, b))
            if i == 1:
                shuffled = [stats[-1]]
                for _ in range(11):
                    order = (
                        rng.random((16, 12)).argsort(axis=1)
                        + 12 * np.arange(16)[:, None]
                    )
                    ix = np.ix_(order.flatten(), order.flatten())
                    shuffled.append(metrics(a[ix], b[ix]))
            if i >= 1:
                for coat in range(3):
                    idx = [k for k, (th, _) in enumerate(sets[i]) if th % 3 == coat][
                        :16
                    ]
                    mat = a[np.ix_(idx, idx)]
                    single[int(i == 1)].append(
                        [m.count(mat, 0.30), int(np.triu(mat < 0.15, 1).sum())]
                    )
            if i < 2:
                xs[i].append(x.byte().cpu().numpy())
                pairs.append(dict(ids=sets[i], near=closest(a), metrics=stats[-1]))
        labels += [s] * 192
        vis[s] = pairs
        out[s] = {
            "old": {
                n: np.mean([r[n] for r in stats[2:]], 0).round(5).tolist()
                for n in stats[0]
            },
            "new": {
                n: np.mean([r[n] for r in shuffled], 0).round(5).tolist()
                for n in stats[0]
            },
        }
        print(s, out[s]["old"]["48"], stats[1]["48"], flush=True)
    summary = {
        k: {
            n: np.mean([v[k][n] for v in out.values()], 0).round(5).tolist()
            for n in stats[0]
        }
        for k in ["old", "new"]
    }
    for name, frames in zip(["old", "new"], xs):
        raw = np.concatenate(frames)
        ok = score(
            cnn, t.tensor(raw, device=xx.device).float()
        ).cpu().numpy() == np.array(labels)
        with ThreadPoolExecutor(10) as pool:
            detected = np.concatenate(list(pool.map(hits, np.array_split(raw, 80))))
        summary[name]["quality"] = {
            "n": len(labels),
            "faces": int(detected.sum()),
            "scene": int(ok.sum()),
        }
    report = dict(
        fixed_16={
            k: np.mean(v, axis=0).round(5).tolist()
            for k, v in zip(["old", "new"], single)
        },
        columns=[
            "greedy_count_0.30",
            "pairs_below_0.15",
            "min_distance",
            "aligned_pairs_corr_above_0.90",
        ],
        baseline_runs=12,
        new_order_runs=12,
        summary=summary,
        by_scene=out,
    )
    (HERE / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (HERE / "examples.json").write_text(json.dumps(vis))
    print(summary, flush=True)


if __name__ == "__main__":
    run(probe())
