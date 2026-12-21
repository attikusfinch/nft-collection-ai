"""Measure sensitivity to the remaining thirty noise channels on a validation split."""

from compare import (
    ROOT,
    Integer,
    t,
    m,
    predict,
    pack,
    features,
    blur,
    count_faces,
    json,
)
from integer import export


@t.no_grad()
def run():
    ids = [(i, seed | 262144) for i, seed in m.random_ids(50, 90701)]
    results = {}
    for scale in (1.0, 1.35, 1.65, 2.0):
        state = t.load(ROOT / "clean1400.pt", weights_only=True)
        state["layers.0.w"][:, :, 2:32] *= scale
        path = ROOT / f"noise{scale}.pt"
        t.save(state, path)
        export(path, ROOT / "trial.bin")
        x = predict(Integer(ROOT / "trial.bin"), ids)
        result = dict(
            packing=sum(pack(f) for f in features(x).split(50)),
            smooth=sum(pack(f) for f in features(blur(x)).split(50)),
            faces=count_faces(x),
        )
        results[scale] = result
        print(scale, result, flush=True)
    (ROOT / "gain.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
