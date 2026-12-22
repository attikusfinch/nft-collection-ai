"""Second scene classifier, balanced across teachers with no anchor families."""

import json
import numpy as np
from render import ROOT, PARENT, read, t, D, previous, old, models, render, score, m
from assess import queue
from evaluate import probe
from network import base
import sys

sys.path.insert(1, str(PARENT / "corpus"))
from config import OUTPUT  # noqa: E402


def anchors(folders):
    return set(np.array([read(f / "references.json")["ids"] for f in folders]).ravel())


def family(name):
    return "-".join(name.split("-")[:2]) if name.startswith("r") else name


def train():
    rng = np.random.default_rng(5712)
    legacy, labels, names = base.pool()
    blocked = {
        family(names[i]) for i in anchors([PARENT / "portrait", PARENT / "spectrum"])
    }
    keep = {}
    for i, name in enumerate(names):
        key = family(name)
        if key not in blocked:
            keep.setdefault(key, i)
    excluded = anchors([ROOT / "a", ROOT / "b"])
    with np.load(OUTPUT / "train.npz") as f:
        assert not f["held"].any()
        fresh, ids = f["x"], f["ids"]
    a, b = [], []
    for theme in m.themes:
        ix = [i for i in keep.values() if labels[i] == theme]
        jx = [i for i in np.flatnonzero(ids == theme) if i not in excluded]
        assert len(ix) and len(jx)
        n = min(len(ix), len(jx))
        a.extend(rng.choice(ix, n, replace=False))
        b.extend(rng.choice(jx, n, replace=False))
    assert np.array_equal(labels[a], ids[b])
    x = t.cat([legacy[a], t.tensor(fresh[b], device=D).float()])
    y = t.tensor(labels[a], device=D, dtype=t.long).repeat(2)
    print("Frames per corpus", len(a))
    return probe((x / 127.5 - 1, y)), len(a)


@t.no_grad()
def check(net, x, labels):
    ok = score(net, x).cpu().numpy() == np.asarray(labels) // 3
    return dict(
        n=len(ok),
        correct=int(ok.sum()),
        by_scene={s: int(ok[np.asarray(labels) // 3 == s].sum()) for s in m.scenes},
    )


if __name__ == "__main__":
    net, count = train()
    result = dict(per_corpus=count)
    with np.load(OUTPUT / "held.npz") as f:
        assert f["held"].all()
        result["held_flux"] = check(net, t.tensor(f["x"], device=D), f["ids"])
    shared = read(ROOT / "paired.json")
    for name, fn, nets, folder in [
        ("variety", old, previous.networks(), PARENT / "variety"),
        ("prism", render, models(), ROOT),
    ]:
        for sample, pairs in [("random", shared), ("queues", queue(folder))]:
            result.setdefault(sample, {})[name] = check(
                net, fn(nets, pairs), np.array(pairs)[:, 0]
            )
    (ROOT / "joint.json").write_text(json.dumps(result, indent=2))
    print(result["random"])
