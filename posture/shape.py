"""Control for mirror, translation and scale when comparing salient silhouettes."""

from compare import ROOT, PREV, Integer, m, predict, cv2, json
import numpy as np
from PIL import Image


def normalize(binary):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n < 2:
        return None
    ix = 1 + stats[1:, 4].argmax()
    x, y, w, h, area = stats[ix]
    if area < 0.035 * 128**2 or area > 0.87 * 128**2:
        return None
    crop = (labels[y : y + h, x : x + w] == ix).astype(np.uint8)
    r = 54 / max(h, w)
    box = cv2.resize(
        crop, (round(w * r), round(h * r)), interpolation=cv2.INTER_NEAREST
    )
    result = np.zeros((64, 64), np.uint8)
    y0, x0 = (64 - np.array(box.shape)) // 2
    result[y0 : y0 + len(box), x0 : x0 + box.shape[1]] = box
    return result


def extract(images, net):
    masks = []
    for i in range(0, len(images), 4):
        x = (
            np.stack([cv2.resize(frame, (192, 192)) for frame in images[i : i + 4]])[
                :, None
            ].astype("f")
            / 255
        )
        x = (
            x - np.array([0.485, 0.456, 0.406], dtype="f")[None, :, None, None]
        ) / np.array([0.229, 0.224, 0.225], dtype="f")[None, :, None, None]
        net.setInput(x)
        for a in net.forward("1959")[:, 0]:
            a = cv2.resize(a, (128, 128))
            masks.append(normalize((a > (a.max() + a.min()) * 0.5).astype("uint8")))
    return masks


def distance(a, b):
    if a is None or b is None:
        return None
    size = int(a.sum() + b.sum())
    pad = cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    overlap = max(
        round(float(cv2.matchTemplate(pad, t, cv2.TM_CCORR).max()))
        for t in (b, b[:, ::-1])
    )
    return 1 - overlap / (size - overlap)


def summary(values):
    valid = [u for u in values if u is not None]
    if not valid:
        return dict(n=0, median=None, p90=None)
    return dict(
        n=len(valid),
        median=round(float(np.median(valid)), 4),
        p90=round(float(np.quantile(valid, 0.9)), 4),
    )


def controls(x):
    shifts = [
        np.array([[1.0, 0, 8], [0, 1, -8]]),
        cv2.getRotationMatrix2D((64, 64), 0, 0.85),
    ]
    return [
        x[:, :, ::-1],
        *[
            np.stack(
                [
                    cv2.warpAffine(u, M, (128, 128), borderMode=cv2.BORDER_REFLECT)
                    for u in x
                ]
            )
            for M in shifts
        ],
    ]


def run():
    net = cv2.dnn.readNetFromONNX(str(ROOT.parent / "research" / "u2netp.onnx"))
    cv2.setNumThreads(6)
    rng = np.random.default_rng(86403)
    ids = [
        (s * 3 + j % 3, (1 << 18) + (k << 16) + int(v))
        for s in m.scenes
        for j, v in enumerate(rng.integers(65536, size=6))
        for k in range(4)
    ]
    out = {}
    previews = []
    for name, fn in [
        ("layout", Integer(PREV / "model.bin", legacy=True)),
        ("posture", Integer(ROOT / "model.bin")),
    ]:
        x = predict(fn, ids).byte().cpu().numpy()
        masks = extract(x, net)
        pairs = [
            (i + a, i + b)
            for i in range(0, len(ids), 4)
            for a in range(4)
            for b in range(a + 1, 4)
        ]
        distances = [distance(masks[i], masks[j]) for i, j in pairs]
        tests = {}
        for kind, y in zip(["mirror", "shift8", "scale85"], controls(x[::8])):
            yy = extract(y, net)
            tests[kind] = summary([distance(a, b) for a, b in zip(masks[::8], yy)])
        stats = {
            s: summary(distances[i * 36 : i * 36 + 36]) for i, s in enumerate(m.scenes)
        }
        out[name] = dict(
            frames=len(x),
            pairs=len(pairs),
            valid=sum(a is not None for a in masks),
            overall=summary(distances),
            controls=tests,
            by_scene=stats,
        )
        print(name, out[name]["overall"], tests, flush=True)
        previews.append(
            np.stack(
                [
                    np.concatenate(
                        (
                            cv2.resize(x[i], (64, 64)),
                            np.zeros((64, 64), np.uint8)
                            if masks[i] is None
                            else masks[i] * 255,
                        ),
                        0,
                    )
                    for i in range(len(x))
                    if i % 24 < 4
                ]
            ).reshape(20, 4, 128, 64)
        )
    grid = np.concatenate(previews, 1).transpose(0, 2, 1, 3).reshape(-1, 512)
    Image.fromarray(grid).save(ROOT / "masks.png")
    (ROOT / "shape.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
