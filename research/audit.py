"""Compare blind compositions with actual composites the student trained on."""

import torch as t
import json
from bench import (
    ROOT,
    switch,
    features,
    m,
    D,
    matched,
    classify,
    materials,
    reserved,
    compose,
)


@t.no_grad()
def run():
    switch(True)
    src, alpha, bg, _ = materials()
    r, b = t.meshgrid(t.arange(960, device=D), t.arange(8, device=D), indexing="ij")
    seen = ~reserved(r, b)
    ref = t.cat(
        [
            features(compose(src, alpha, bg, i, j))
            for i, j in zip(r[seen].split(128), b[seen].split(128))
        ]
    )
    assert len(ref) == 5760
    # Second seed stream fixed independently of the 400 development examples.
    ids = m.random_ids(100, 54173)
    rows, settings = matched(ids)
    test = reserved(rows, settings)
    output = m.forward(ids)
    nearest = 1 - (features(output) @ ref.T).amax(1)
    full = features(m.pool()[0])
    nearest_all = 1 - (features(output) @ full.T).amax(1)
    clip = m.clip_model()
    hit = t.tensor(classify(output, ids, clip), device=D)
    switch(False)
    old = t.tensor(classify(m.forward(ids), ids, clip), device=D)
    result = dict(
        n=len(ids),
        hybrid=int(old.sum()),
        factor=int(hit.sum()),
        wins=int((hit & ~old).sum()),
        losses=int((~hit & old).sum()),
    )
    for name, mask in [("seen", ~test), ("held", test)]:
        result[name] = dict(
            n=int(mask.sum()),
            recognized=int((mask & hit).sum()),
            nearest_train=m.quant(nearest[mask]),
            far_train=int((mask & (nearest > 0.3)).sum()),
            far_both_recognized=int(
                (mask & hit & (nearest > 0.3) & (nearest_all > 0.3)).sum()
            ),
        )
    print(result)
    (ROOT / "audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
