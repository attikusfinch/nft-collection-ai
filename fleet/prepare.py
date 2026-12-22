"""Select eight additional families per scene and coat, disjoint from active Spectrum anchors."""

from pathlib import Path
import sys
import json
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "posture"
sys.path.insert(1, str(OLD))
from data import t, D, base, training_data, show  # noqa: E402
from planner import Generator  # noqa: E402,F401

sys.path.insert(
    0, str(OLD)
)  # Resolve integer.py and compare.py before the older conv modules.


def boxes(xs):
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    )
    out = []
    for a in xs:
        rect = face.detectMultiScale(
            a, scaleFactor=1.05, minNeighbors=4, minSize=(23, 23)
        )
        out.append(max(rect, key=lambda p: p[2], default=(0, 0, 0, 0)))
    return out


@t.no_grad()
def run():
    cv2.setNumThreads(1)
    x, c, curated, keep = training_data()
    meta = t.load(OLD / "ranked.pt", weights_only=True)
    assert np.array_equal(keep, meta["keep"].cpu().numpy())
    names = base.pool()[2][keep]
    feat = meta["feat"]
    import open_clip

    net, _, text = base.clip_model()
    cat = net.encode_text(
        open_clip.get_tokenizer("ViT-B-32")(
            [
                "a close up photo of an adorable kitten with clear eyes and ears",
                "a kitten",
                "a landscape with no animals",
                "objects with no animals",
                "a still life without animals",
                "a deformed scary alien",
            ]
        ).to(D),
        normalize=True,
    )
    p = feat @ cat.T
    presence = (p[:, :2].mean(1) - p[:, 2:].amax(1)).cpu().numpy()
    logits = feat @ text.T
    margin = logits - logits.mean(1, keepdim=True)
    with ThreadPoolExecutor(10) as p:
        rect = np.concatenate(
            list(
                p.map(
                    boxes,
                    np.array_split(((x + 1) * 127.5).round().byte().cpu().numpy(), 12),
                )
            )
        )
    result = []
    prior = np.array(
        json.loads((HERE.parent / "portrait/references.json").read_text())["ids"]
    )
    extra = json.loads((HERE.parent / "spectrum/references.json").read_text())["ids"]
    masks = json.loads((HERE.parent / "spectrum/guard.json").read_text())["mask"]
    inverse = {v: k for k, v in enumerate(keep)}
    for ix in prior.flatten():
        assert ix in inverse
    # Require different source families even for the six crops of one r-file.
    for k in base.themes:
        ix = t.where(c == k)[0]
        rows = ix.tolist()
        f = F.avg_pool2d(x[ix, None], 6).flatten(1)
        f = F.normalize(f - f.mean(1, keepdim=True))
        sim = (f @ f.T).cpu().numpy()
        size = rect[rows, 2]
        relevance = margin[ix, k // 3 - int(k >= 18)].cpu().numpy()
        quality = (
            relevance
            + 0.95 * presence[rows]
            + 0.022 * (size > 0)
            + 0.008 * (size.clip(0, 60) / 60)
            + 0.005 * curated[rows]
        )
        old = [rows.index(inverse[v]) for v in prior[len(result)]]
        group = len(result)
        for j, v in enumerate(extra[group]):
            if masks[group][j // 2 + 4 * (j % 2)]:
                old.append(rows.index(inverse[v]))
        selected = old.copy()
        # Prefer a clean face and the requested scene over background diversity.
        quality += (
            0.042 * (size > 0) + 0.008 * (size.clip(0, 52) / 52) + 0.40 * relevance
        )

        def family(i):
            key = names[rows[i]]
            return "-".join(key.split("-")[:2]) if key.startswith("r") else key

        for n in range(8):
            score = quality.copy()
            if selected:
                score -= 0.018 * sim[:, selected].max(1) + 0.08 * np.maximum(
                    0, sim[:, selected].max(1) - 0.65
                )
            used = {family(i) for i in selected}
            for j in range(len(rows)):
                if family(j) in used:
                    score[j] = -np.inf
            if not np.isfinite(score).any():
                raise ValueError((k, len(old), len(selected)))
            selected.append(int(score.argmax()))
        assert len({family(j) for j in selected}) == len(old) + 8
        result.append([rows[j] for j in selected[len(old) :]])
    ids = np.array(result)
    (HERE / "references.json").write_text(
        json.dumps(dict(ids=keep[ids].tolist(), boxes=rect[ids].tolist()))
    )
    show((x[ids[::3]].flatten(0, 1) + 1) * 0.5, HERE / "references.png", 8)
    print("detected", np.count_nonzero(rect[ids, 2]), flush=True)


if __name__ == "__main__":
    run()
