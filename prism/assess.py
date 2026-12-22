"""Paired random seeds and then the two separately curated mint queues."""

import json
from pathlib import Path
import numpy as np
from render import (
    ROOT,
    PARENT,
    previous,
    t,
    m,
    probe,
    score,
    old,
    models,
    render,
    read,
    details,
    distances,
    rgb,
    classify,
    targets,
    prism_colors,
)


def queue(path):
    choices = read(Path(path) / "queue.json")
    return [
        (3 * s + c, choices[3 * i + c][j])
        for i, s in enumerate(m.scenes)
        for j in range(64)
        for c in range(3)
    ]


def diversity(x, n):
    grouped = []
    for scene in x.split(n):
        a, b = distances(scene)
        grouped.append([m.count(a, 0.30), int(np.triu(b < 0.10, 1).sum())])
    return dict(
        compositions=float(np.mean(grouped, axis=0)[0]),
        similar_pairs=float(np.mean(grouped, axis=0)[1]),
        by_scene=grouped,
    )


@t.no_grad()
def evaluate(cnn, clip):
    prev = previous.networks()
    nets = models()
    shared = m.random_ids(100, 54173)
    (ROOT / "paired.json").write_text(json.dumps(shared))
    result = dict(random={}, queues={})
    for name, fn, net, folder in [
        ("variety", old, prev, PARENT / "variety"),
        ("prism", render, nets, ROOT),
    ]:
        for test, ids in [("random", shared), ("queues", queue(folder))]:
            x = fn(net, ids)
            n = len(ids) // 20
            ok = score(cnn, x).cpu().numpy() == np.array([k // 3 for k, s in ids])
            report = dict(n=len(ids), probe=int(ok.sum()), **details(x))
            if test == "random":
                if name == "prism":
                    report["old_palette_clip"] = int(classify(x, ids, clip).sum())
                    prism_colors()
                scene = classify(x, ids, clip)
                report.update(clip=int(scene.sum()), both=int((scene & ok).sum()))
                report["by_scene"] = {
                    k: int(sum(row))
                    for k, row in zip(m.scenes, (scene & ok).reshape(20, n))
                }
                report["diversity"] = diversity(x, n)
                if name == "prism":
                    th, sd = np.array(ids).T
                    target = targets()[th - 3 * (th >= 18), sd >> 15]
                    report["anchor_mae"] = float((target - x).abs().mean())
                    report["exact_anchor_copies"] = int(
                        (target == x).all(1).all(1).sum()
                    )
            else:
                for count in [48, 192]:
                    report[str(count)] = diversity(
                        x.reshape(20, 192, 128, 128)[:, :count].flatten(0, 1), count
                    )
                import hashlib

                report["unique_rgb"] = len(
                    {hashlib.sha256(p.tobytes()).digest() for p in rgb(x, ids)}
                )
            print(
                name,
                test,
                {k: v for k, v in report.items() if not isinstance(v, dict)},
                flush=True,
            )
            result[test][name] = report
    (ROOT / "scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cnn = probe()
    with t.no_grad():
        evaluate(cnn, m.clip_model())
