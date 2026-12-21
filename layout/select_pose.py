"""Score candidate planner snapshots on a separate, fixed validation seed."""

from compare import (
    ROOT,
    PREV,
    Integer,
    t,
    m,
    predict,
    features,
    blur,
    pack,
    count_faces,
    json,
)
from integer import export
import sys


@t.no_grad()
def run(steps):
    ids = m.random_ids(50, 7051)
    scores = {}
    for it in [0, *steps]:
        if not it:
            fn = Integer(PREV / "model.bin", legacy=True)
        else:
            export(ROOT / f"pose{it}.pt", ROOT / f"trial{it}.bin")
            fn = Integer(ROOT / f"trial{it}.bin")
        x = predict(fn, ids)
        v = features(x)
        b = features(blur(x))
        row = dict(
            faces=count_faces(x),
            packing=sum(pack(f) for f in v.split(50)),
            blurred=sum(pack(f) for f in b.split(50)),
        )
        scores[it] = row
        print(it, row, flush=True)
    (ROOT / "selection.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    run([int(n) for n in sys.argv[1:]])
