"""Remove pairs with similar framing across *all* scenes, preserving holdout assignments."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from config import OUTPUT, THEMES
from curation import atomic
from composition import patches


def conflicts(x, threshold=0.90, block=256):
    # Full comparisons across themes. Materialize only the boolean graph, not
    # the eighteen dense score matrices.
    core, variants = patches(x)
    n = len(core)
    adj = np.zeros((n, n), bool)
    for other in variants:
        for start in range(0, n, block):
            end = min(start + block, n)
            adj[start:end] |= core[start:end] @ other.T > threshold
    adj |= adj.T.copy()
    np.fill_diagonal(adj, False)
    return adj


def separate(adj, quality, seeds):
    # Prefer the least connected framing. In an isolated pair the frame with
    # higher measured quality wins. Never move an example between splits.
    available = np.ones(len(adj), bool)
    selected = np.zeros(len(adj), bool)
    for i in np.lexsort((seeds, -quality, adj.sum(1))):
        if available[i]:
            selected[i] = True
            available[adj[i]] = False
    if np.any(adj[selected][:, selected]):
        raise ValueError("Retained a conflicting pair")
    return selected


def write_split(folder=OUTPUT):
    folder = Path(folder)
    with np.load(folder / "pool.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    scores = {
        s["seed"]: s["quality"]
        for f in sorted((folder / "rounds").glob("*.json"))
        for s in json.loads(f.read_text())
        if not s["reject"]
    }
    q = np.asarray([scores[k] for k in data["seeds"]])
    adj = conflicts(data["x"])
    keep = separate(adj, q, data["seeds"])
    held = data["held"]
    report = dict(
        total=len(keep),
        kept=int(keep.sum()),
        close_pairs=int(adj.sum() // 2),
        between_splits_before=int(adj[held][:, ~held].sum()),
        between_splits_after=int(adj[keep & held][:, keep & ~held].sum()),
    )
    for label, ix in [("train", keep & ~held), ("held", keep & held)]:
        totals = Counter(data["ids"][ix].tolist())
        report[label] = dict(
            n=int(ix.sum()), themes=len(totals), counts={t: totals[t] for t in THEMES}
        )
        tmp = folder / f"{label}.tmp"
        with tmp.open("wb") as f:
            np.savez(f, **{k: v[ix] for k, v in data.items()})
        tmp.replace(folder / f"{label}.npz")
    atomic(folder / "split.json", report)
    print({k: v if not isinstance(v, dict) else v["n"] for k, v in report.items()})


if __name__ == "__main__":
    write_split()
