"""Evaluate both exported models using one fixed probe, including low-pass diversity."""

from integer import Integer
from model import ROOT, base, t, D, training_data, prior_data
from evaluate import features, classify, rgb, m, probe, score
import torch.nn.functional as F
from PIL import Image
import json
import cv2

from concurrent.futures import ThreadPoolExecutor

cv2.setNumThreads(1)


def detect(images):
    faces = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    )
    return sum(
        len(
            faces.detectMultiScale(
                u, scaleFactor=1.05, minNeighbors=3, minSize=(24, 24)
            )
        )
        > 0
        for u in images
    )


def count_faces(x):
    with ThreadPoolExecutor(max_workers=10) as pool:
        return sum(
            pool.map(detect, [part.numpy() for part in x.byte().cpu().split(125)])
        )


PREV = ROOT.parent / "experts"


def blur(x):
    return F.interpolate(
        F.avg_pool2d(x[:, None], 4),
        scale_factor=4,
        mode="bilinear",
        align_corners=False,
    )[:, 0]


def details(x):
    g = t.cat([x.diff(dim=2), x.transpose(1, 2).diff(dim=2)]).abs().mean((0, 1))
    j = t.arange(1, 128, device=D) % 4
    p = x[:, 1:-1, 1:-1]
    lap = 4 * p - x[:, 2:, 1:-1] - x[:, :-2, 1:-1] - x[:, 1:-1, :-2] - x[:, 1:-1, 2:]
    a = t.arange(1, 128, device=D) % 8
    return dict(
        face_hits=count_faces(x),
        seam8=float(g[a == 0].mean() / g[a != 0].mean()),
        inner=float(g[j != 0].mean()),
        seam=float(g[j == 0].mean() / g[j == 2].mean()),
        mean_gradient=float(g.mean()),
        laplacian_mad=float(lap.abs().mean()),
    )


def predict(net, ids):
    return t.cat([net(ids[j : j + 200]) for j in range(0, len(ids), 200)])


def pack(x):
    return m.count((1 - x @ x.T).cpu().numpy(), 0.30)


@t.no_grad()
def compare(cnn):
    raw, classes, _ = base.pool()
    _, _, held, old = prior_data()
    _, _, _, keep = training_data()
    ids = m.random_ids(100, 54173)
    cls = t.tensor([i // 3 for i, _ in ids], device=D)
    ref = features(t.cat([raw, raw.flip(2)]))
    clip = base.clip_model()
    probe_held = int(
        (score(cnn, raw[held]) == t.tensor(classes[held] // 3, device=D)).sum()
    )
    results = dict(
        train=[len(old), len(keep)],
        n=len(ids),
        probe_held20=probe_held,
        source=details(raw[:2000]),
        models={},
    )
    print("reference", results, flush=True)
    panels = []
    for name, fn in [
        ("experts", Integer(PREV / "model.bin", legacy=True)),
        *(
            (name, Integer(ROOT / (name + ".bin")))
            for name in ["base", "gan", "refined"]
            if (ROOT / (name + ".bin")).exists()
        ),
        ("direct", Integer(ROOT / "model.bin")),
    ]:
        x = predict(fn, ids)
        a = t.tensor(classify(x, ids, clip), device=D)
        b = score(cnn, x) == cls
        f = features(x)
        nearest = 1 - (f @ ref.T).amax(1)
        far = nearest > 0.30
        result = dict(
            clip=int(a.sum()),
            probe=int(b.sum()),
            joint=int((a & b).sum()),
            far=int(far.sum()),
            far_joint=int((far & a & b).sum()),
            nearest=base.quant(nearest),
            **details(x),
        )
        print(name, result, flush=True)
        result["by_scene"] = {
            s: int((a & b)[j * 100 : j * 100 + 100].sum())
            for j, s in enumerate(m.scenes)
        }
        results["models"][name] = result
        sel = [
            m.scenes.index(s) * 100 + j
            for s in [6, 3, 7, 13, 18, 14, 17, 20]
            for j in range(4)
        ]
        if name in ("base", "gan", "refined"):
            continue
        panels.append(rgb(x[sel], [ids[j] for j in sel]))
    out = Image.new("RGB", (8 * 128, 8 * 128))
    for i in range(32):
        for k in range(2):
            out.paste(panels[k][i], (128 * (2 * (i % 4) + k), 128 * (i // 4)))
    out.save(ROOT / "pairs.png")
    (ROOT / "scores.json").write_text(json.dumps(results, indent=2))


@t.no_grad()
def census():
    ids = m.random_ids(2000)
    results = {}
    for name, net in [
        ("experts", Integer(PREV / "model.bin", legacy=True)),
        ("direct", Integer(ROOT / "model.bin")),
    ]:
        stats = {}
        for i, s in enumerate(m.scenes):
            x = predict(net, ids[2000 * i : 2000 * i + 2000])
            stats[s] = dict(packing=pack(features(x)), blurred=pack(features(blur(x))))
        results[name] = dict(
            n=len(ids),
            by_scene=stats,
            **{
                key: sum(s[key] for s in stats.values())
                for key in ["packing", "blurred"]
            },
        )
        print(
            name,
            results[name]["packing"],
            results[name]["blurred"],
            stats[6],
            flush=True,
        )
    (ROOT / "census.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare(probe())
    census()