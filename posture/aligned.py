"""Same-coat comparisons with contrast, reflection and translation alignment."""

from compare import ROOT, PREV, Integer, t, m, predict, json
import torch.nn.functional as F
import numpy as np


def descriptor(x):
    # Two means per cell: brightness and unsigned internal edge strength.
    cells = x.view(-1, 16, 8, 16, 8)
    level = cells.mean((2, 4))
    edges = cells.diff(dim=2).abs().mean((2, 4)) + cells.diff(dim=4).abs().mean((2, 4))
    return t.stack((level, edges), dim=1)


def unit(x):
    x = x.flatten(2)
    return F.normalize(x - x.mean(-1, keepdim=True), dim=2).transpose(0, 1).contiguous()


def distance(x):
    desc = descriptor(x)
    best = x.new_zeros(len(x), len(x))
    for u in (desc, desc.flip(-1)):
        for i in range(-4, 5):
            for j in range(-4, 5):
                a = unit(
                    desc[:, :, max(0, i) : 16 + min(i, 0), max(0, j) : 16 + min(j, 0)]
                )
                b = unit(
                    u[:, :, max(0, -i) : 16 - max(i, 0), max(0, -j) : 16 - max(j, 0)]
                )
                score = t.bmm(a, b.transpose(1, 2))
                best = t.maximum(best, (score[0].abs() + score[1]) * 0.5)
    return (1 - t.maximum(best, best.T)).clamp_min(0)


def calibrate(x):
    # Each row maps to the same image under the indicated nuisance transform.
    checks = {}
    for name, y in [
        ("shift8", x.roll(8, 1)),
        ("shift16", x.roll(-16, 2)),
        ("shift32", x.roll((32, -32), (1, 2))),
        ("flip", x.flip(2)),
        ("negative", 255 - x),
        ("exposure", x * 0.7 + 16),
    ]:
        d = distance(t.cat((x, y)))[: len(x), len(x) :].diag()
        checks[name] = float(d.max())
        assert checks[name] < 0.002
    return checks


@t.no_grad()
def run():
    ids = m.random_ids(2000)
    results = {}
    for name, net in [
        ("layout", Integer(PREV / "model.bin", legacy=True)),
        ("posture", Integer(ROOT / "model.bin")),
    ]:
        stats = {}
        for i, scene in enumerate(m.scenes):
            subset = ids[i * 2000 : i * 2000 + 2000]
            x = predict(net, subset)
            if i == 0:
                results[name] = {"controls": calibrate(x[:200])}
            distances = []
            counts = np.zeros(3, dtype=int)
            for coat in range(3):
                images = x[
                    [j for j, (theme, _) in enumerate(subset) if theme % 3 == coat]
                ]
                d = distance(images)
                mat = d.cpu().numpy()
                counts += [m.count(mat, cut) for cut in (0.15, 0.20, 0.25)]
                distances.append(d.fill_diagonal_(2).amin(1))
            stats[scene] = dict(
                counts=counts.tolist(), median=float(t.cat(distances).median())
            )
            print(name, scene, stats[scene], flush=True)
        results[name].update(
            by_scene=stats,
            totals=np.sum([a["counts"] for a in stats.values()], axis=0).tolist(),
        )
    (ROOT / "aligned.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
