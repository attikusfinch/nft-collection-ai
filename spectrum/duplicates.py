"""Check exact RGB equality and first-round similarity on simulated mint orders."""

import hashlib
import numpy as np
from compare_more import ROOT, Focus, t, json, predict, m, features, pack, write


@t.no_grad()
def run():
    data = json.loads((ROOT / "draws.json").read_text())
    mask = json.loads((ROOT / "guard.json").read_text())["mask"]
    palettes = np.array(
        [p or [[0] * 768] * 4 for p in data["palettes"]], dtype=np.uint8
    ).reshape(63, 4, 256, 3)
    nets = [Focus(ROOT.parent / "focus/model.bin"), Focus(ROOT / "model.bin")]
    seen = [set(), set()]
    report = [{}, {}]
    for j, s in enumerate(m.scenes):
        rows = data["ids"][2000 * j : 2000 * (j + 1)]
        ids = [(k, r) for k, r, _ in rows]
        a = predict(nets[0], ids)
        b = a.clone()
        ix = [i for i, (k, r) in enumerate(ids) if r & 32768]
        b[ix] = predict(nets[1], [ids[i] for i in ix])
        for mode in range(2):
            if mode:
                fallback = [
                    i
                    for i, (k, r) in enumerate(ids)
                    if r & 32768 and not mask[k - 3 * (k >= 18)][r >> 16]
                ]
                b[fallback] = a[fallback]
            before = len(seen[mode])
            for pixels, (k, _, light) in zip(b.byte().cpu().numpy(), rows):
                seen[mode].add(hashlib.sha256(palettes[k, light, pixels]).digest())
            f = features(b)
            sim = (f[:48] @ f[:48].T).tril(-1)
            pos = int(sim.argmax())
            report[mode][s] = dict(
                unique_rgb=len(seen[mode]) - before,
                first48_packing=pack(f[:48]),
                closest_first48=[pos // 48 + 1, pos % 48 + 1],
                closest_distance=round(float(1 - sim.max()), 4),
                packing=pack(f),
            )
        print(s, report[0][s], flush=True)
    write(
        "duplicates.json",
        {
            name: dict(n=len(data["ids"]), unique_rgb=len(seen[i]), by_scene=report[i])
            for i, name in enumerate(["spectrum", "filtered"])
        },
    )


if __name__ == "__main__":
    run()
