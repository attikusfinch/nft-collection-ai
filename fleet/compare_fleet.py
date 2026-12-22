"""Measure all selected seeds against Variety, with equal numbers of purchases."""

from rank import (
    ROOT,
    V,
    t,
    Focus,
    networks,
    read,
    json,
    m,
    render,
    np,
    probe,
    score,
    hits,
    cv2,
    ThreadPoolExecutor,
)
from benchmark import distances
from compare import rgb
import hashlib


def stats(d, blur):
    i, j = np.triu_indices(len(d), 1)
    return np.array(
        [m.count(d, 0.30), int((d[i, j] < 0.15).sum()), int((blur[i, j] < 0.10).sum())]
    )


def order(rng):
    # One group per generator, per coat, in the same order as the contract.
    return np.stack([q * 4 + rng.permutation(4) for q in range(16)])


def balanced(rng, n):
    idx = np.array([[order(rng) for _ in range(3)] for _ in range(n)])
    out = []
    for j in range(64):
        for g in range(n):
            for coat in rng.permutation(3):
                out.append((g * 3 + coat) * 64 + idx[g, coat, j // 4, j % 4])
    return np.array(out)


@t.no_grad()
def run(cnn):
    prev = networks()
    net = Focus(ROOT / "model.bin")
    deck = np.array([read(V / "queue.json"), read(ROOT / "queue.json")])
    assert deck.shape == (2, 60, 64)
    for row in deck[1]:
        assert len(set(row)) == 64 and (row % 32768 >= 4).all()
        assert (np.bincount(row >> 15) == 4).all()
        assert len(set(row[:8] >> 16)) == 8
    results = {}
    gallery = {}
    rng = np.random.default_rng(9821)
    all_frames = [[], []]
    labels = []
    hashes = set()
    cv2.setNumThreads(1)
    for ix, s in enumerate(m.scenes):
        seeds = deck[:, ix * 3 : ix * 3 + 3, :].reshape(2, 192)
        th = np.arange(s * 3, s * 3 + 3).repeat(64)
        ids = [list(zip(th.tolist(), r.tolist())) for r in seeds]
        x0 = render(prev, th, seeds[0])
        x1 = net(ids[1])
        frames = t.cat((x0, x1))
        for im in rgb(frames, ids[0] + ids[1]):
            hashes.add(hashlib.sha256(im.tobytes()).digest())
        labels += [s] * 192
        all_frames[0].append(x0.byte().cpu().numpy())
        all_frames[1].append(x1.byte().cpu().numpy())
        d, b = distances(frames)
        samples = []
        for repeat in range(12):
            a = balanced(rng, 1)
            z = balanced(rng, 2)
            if repeat == 0:
                gallery[s] = [
                    [int(th[k % 192]), int(seeds[k // 192, k % 192]), int(k // 192)]
                    for k in z
                ]
            samples.append(
                [
                    [
                        stats(d[np.ix_(p[:n], p[:n])], b[np.ix_(p[:n], p[:n])])
                        for p in (a, z)
                    ]
                    for n in [24, 48, 96, 192]
                ]
            )
        results[s] = np.mean(samples, axis=0)
        print(s, results[s][-1].tolist(), flush=True)
    means = np.mean(list(results.values()), axis=0)
    quality = []
    per_scene = {s: [] for s in m.scenes}
    for frames in all_frames:
        raw = np.concatenate(frames)
        ok = score(
            cnn, t.tensor(raw, device=x0.device).float()
        ).cpu().numpy() == np.array(labels)
        with ThreadPoolExecutor(10) as pool:
            found = np.concatenate(list(pool.map(hits, np.array_split(raw, 80))))
        quality.append(dict(n=len(labels), faces=int(found.sum()), scene=int(ok.sum())))
        for s in m.scenes:
            ix = np.array(labels) == s
            per_scene[s].append(
                dict(
                    n=int(ix.sum()), faces=int(found[ix].sum()), scene=int(ok[ix].sum())
                )
            )
    report = dict(
        orders=[24, 48, 96, 192],
        columns=["distinct", "close_pairs", "aligned_close_pairs"],
        variants=["variety", "fleet"],
        repeats=12,
        mean=means.round(4).tolist(),
        quality_by_generator=quality,
        quality_by_scene=per_scene,
        all_queue_rgb_unique=len(hashes),
        by_scene={s: v.round(4).tolist() for s, v in results.items()},
    )
    print(quality, len(hashes), means.tolist())
    (ROOT / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "samples.json").write_text(json.dumps(gallery))


if __name__ == "__main__":
    run(probe())
