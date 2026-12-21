"""Order the shortlist jointly across coats, limiting repeats of the same source."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
guard = np.array(json.loads((ROOT.parent / "spectrum/guard.json").read_text())["mask"])


def order(ix, seed, feat, ok, face):
    slot = seed >> 15
    coat = np.arange(len(seed)) // (len(seed) // 3)
    fallback = guard[ix * 3 + coat, slot // 2] == 0
    family = 16 * coat + np.where(fallback, slot & ~1, slot)
    keys = coat * 16 + slot
    uses = np.zeros(48, dtype=int)
    last = np.full(48, -88)
    # Favor a gap across randomized groups of four, even when the two
    # slots use the same filtered branch. Score all coats together.
    sim = (feat @ feat.T).clip(-1, 1)
    distance = np.ones(len(seed))
    available = np.ones(len(seed), bool)
    picked = [[] for _ in range(3)]
    recent = []
    for j in range(64):
        for c in [(j + i) % 3 for i in range(3)]:
            valid = available & (coat == c) & (uses[keys] < 4)
            if j < (12 if ix == 5 else 8):  # pirate is sixth in the compact scene list
                valid &= last[family] < 0
            elapsed = j // 4 - last[family]
            quality = 0.110 * ok + 0.072 * face
            recency = 1 - sim[:, recent[-24:]].max(1) if recent else 0
            # Keep different base compositions in front, then spread
            # additional seeds apart both globally and in the current group.
            value = quality + distance.clip(0, 0.56) + 0.24 * recency
            value -= np.maximum(0, 2 - elapsed) * 0.42
            value += np.where(last[family] < 0, 0.18, 0)
            value += 0.017 * (4 - uses[keys])
            i = np.argmax(np.where(valid, value, -np.inf))
            assert valid[i]
            picked[c].append(int(seed[i]))
            recent.append(i)
            uses[keys[i]] += 1
            last[family[i]] = j // 4
            distance = np.minimum(distance, 1 - sim[i])
            available[i] = False
    assert np.all(uses == 4)
    return picked


if __name__ == "__main__":
    data = np.load(ROOT / "pool.npz")
    queue = []
    for i in range(20):
        queue.extend(order(i, *(data[k][i] for k in ["seed", "feat", "ok", "face"])))
    (ROOT / "queue.json").write_text(json.dumps(queue, indent=1) + "\n")