"""Calibrate one bit per proposed replacement, entirely off chain."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from compare_more import ROOT, Focus, t, predict, m, write
from compare import score, probe


def hits(batch):
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    )
    return [
        int(len(face.detectMultiScale(x, 1.05, 3, minSize=(24, 24))) > 0) for x in batch
    ]


@t.no_grad()
def run(cnn):
    cv2.setNumThreads(1)
    trial = [1346, 7373, 14539, 21014, 28329]
    ids = [
        (3 * s + c, (j << 16) | 32768 | u)
        for s in m.scenes
        for c in range(3)
        for j in range(8)
        for u in trial
    ]
    assert len(ids) == 480 * len(trial)

    def quality(path):
        x = predict(Focus(path), ids)
        good = score(cnn, x).cpu().numpy() == np.array([a // 3 for a, _ in ids])
        with ThreadPoolExecutor(4) as pool:
            found = np.concatenate(
                list(pool.map(hits, np.array_split(x.byte().cpu().numpy(), 24)))
            )

        def counts(a):
            return a.reshape(480, -1).sum(1)

        return counts(found), counts(good)

    f0, s0 = quality(ROOT.parent / "focus/model.bin")
    f1, s1 = quality(ROOT / "model.bin")
    use = (f1 >= f0 - 1) & (s1 >= s0 - 1)
    print(
        int(use.sum()),
        int(f0.sum()),
        int(np.where(use, f1, f0).sum()),
        int(s0.sum()),
        int(np.where(use, s1, s0).sum()),
    )
    write(
        "guard.json",
        dict(
            trial=trial,
            enabled=int(use.sum()),
            mask=use.astype(int).reshape(60, 8).tolist(),
        ),
    )


if __name__ == "__main__":
    run(probe())
