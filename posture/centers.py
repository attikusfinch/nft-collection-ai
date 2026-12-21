"""Measure face placement and scale only where both models have a detection."""

from compare import ROOT, PREV, Integer, predict, m, cv2, ThreadPoolExecutor, json
import numpy as np


def detect(xs):
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    )
    out = []
    for frame in xs:
        boxes = detector.detectMultiScale(
            frame, scaleFactor=1.05, minNeighbors=3, minSize=(24, 24)
        )
        if len(boxes):
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            out.append((x + w / 2, y + h / 2, w))
        else:
            out.append((np.nan,) * 3)
    return out


def run():
    ids = m.random_ids(100, 54173)
    labels = np.array(ids)[:, 0]
    boxes = {}
    for name, net in [
        ("layout", Integer(PREV / "model.bin", legacy=True)),
        ("posture", Integer(ROOT / "model.bin")),
    ]:
        frames = predict(net, ids).byte().cpu().numpy()
        with ThreadPoolExecutor(max_workers=6) as pool:
            boxes[name] = np.vstack(list(pool.map(detect, np.array_split(frames, 16))))
    common = np.isfinite(boxes["layout"][:, 0]) & np.isfinite(boxes["posture"][:, 0])
    out = {"matched": int(common.sum())}
    for name, x in boxes.items():

        def report(mask):
            residuals = []
            for theme in np.unique(labels[mask]):
                subset = x[mask & (labels == theme)]
                if len(subset) > 1:
                    residuals.append(subset - subset.mean(0))
            if not residuals:
                return None
            delta = np.concatenate(residuals)
            return dict(
                n=len(delta),
                center_rms=float(np.sqrt(np.square(delta[:, :2]).sum(1).mean())),
                width_rms=float(np.sqrt(np.square(delta[:, 2]).mean())),
            )

        out[name] = dict(
            all=report(common),
            by_scene={s: report(common & (labels // 3 == s)) for s in m.scenes},
        )
        print(name, out[name]["all"], out[name]["by_scene"][6])
    (ROOT / "centers.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
