"""Audit the unique training families available to each theme."""

import json
import numpy as np
from pathlib import Path

here = Path(__file__).resolve().parent
parent = here.parent


def examples(folder):
    return json.loads((parent / folder / "references.json").read_text())["ids"]


def family(n):
    return "-".join(n.split("-")[:2]) if n.startswith("r") else n


def count():
    pool = np.load(parent / "pool.npz")
    names, ids = pool["names"], pool["ids"]
    a, b, c = examples("portrait"), examples("spectrum"), examples("fleet")
    guard = json.loads((parent / "spectrum/guard.json").read_text())["mask"]
    stats = {}
    for i in range(60):
        th = i + 3 * (i >= 15)
        source = set(map(family, names[ids == th]))
        old = a[i] + [v for j, v in enumerate(b[i]) if guard[i][j // 2 + 4 * (j % 2)]]
        original = set(map(family, names[old]))
        extra = set(map(family, names[c[i]]))
        assert len(original) == len(old) and len(extra) == 8 and not original & extra
        assert np.all(ids[old + c[i]] == th)
        stats[th] = [len(source), len(original), len(extra)]
    raw, before, added = map(int, np.sum(list(stats.values()), axis=0))
    report = dict(
        pool=len(ids),
        families_including_holdout=raw,
        original=before,
        added=added,
        combined=before + added,
        unassigned_including_holdout=raw - before - added,
        by_theme=stats,
    )
    (here / "data.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "by_theme"})


if __name__ == "__main__":
    count()
