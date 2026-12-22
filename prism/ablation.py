"""Measure paired face restoration on unseen illumination seeds within each bank."""

import json
import sys
from render import ROOT, Focus, t, m, targets, rgb, predict
from face import roi, indices
from integer import Integer
from compare import count_faces
from PIL import Image


@t.no_grad()
def run(bank):
    k = int(bank == "b")
    path = ROOT / bank / "model.bin"
    before = Integer(path, both_styles=True)
    after = Focus(path)
    selected = targets()[:, k::2].flatten(0, 1)
    ids = [
        (
            theme,
            (style << 16)
            | (k << 15)
            | ((15313 * n + 2053 * theme + 4187 * style + 7817) % 32768),
        )
        for n in range(3)
        for theme in m.themes
        for style in range(8)
    ]
    group = indices(ids)
    loc = roi(after.pos[group])
    ref = selected.repeat(3, 1, 1)[loc]
    raw = predict(before, ids).float()
    restored = predict(after, ids).float()
    outside = restored != raw
    outside[loc] = False
    assert not outside.any()

    def measure(x):
        a = x[loc]
        return dict(
            face_hits=count_faces(x),
            mae=float((a - ref).abs().mean()),
            edge_mae=float((a.diff(dim=2) - ref.diff(dim=2)).abs().mean()),
        )

    metrics = dict(n=len(ids), before=measure(raw), after=measure(restored))
    print(bank, metrics, flush=True)
    (ROOT / bank / "restoration.json").write_text(json.dumps(metrics, indent=2))
    chosen = [
        (3 * scene + c) * 8 + 2 * c
        for scene in (3, 5, 6, 12, 13, 16, 17)
        for c in range(3)
    ]
    pairs = Image.new("RGB", (768, 896))
    for j, x in enumerate([raw, restored]):
        for i, pic in enumerate(rgb(x[chosen], [ids[i] for i in chosen])):
            pairs.paste(pic, (128 * (2 * (i % 3) + j), 128 * (i // 3)))
    pairs.save(ROOT / bank / "restoration.png")


if __name__ == "__main__":
    run(sys.argv[1])
