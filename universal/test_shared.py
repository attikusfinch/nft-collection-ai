"""Evaluate the exported integer network on held-out scenes and synthetic pairs."""

import numpy as np
from fit_shared import (
    ROOT,
    BASE,
    D,
    t,
    base,
    json,
    roi,
    routing,
    blur,
    metrics,
    blocks,
    join,
    PREV,
    family,
)
from face import indices, Focus, Integer, predict
from compare import m as sampling, rgb
from prepare import boxes
from PIL import Image


class SharedInteger(Integer):
    def __init__(self, path):
        super().__init__(BASE / "model.bin", both_styles=True)
        self.pos = routing()
        self.head = []
        with path.open("rb") as f:
            for _ in range(2):
                w, m, b = [
                    t.tensor(np.fromfile(f, dt, n).astype("int64"), device=D)
                    for dt, n in [("i1", 4096), ("<u4", 64), ("<i8", 64)]
                ]
                self.head.append((w.view(64, 64).float(), m, b))
            assert not f.read(1)

    def patch(self, x):
        src = blocks(x)
        h = src.long() >> 2
        for i, (w, m, b) in enumerate(self.head):
            h = ((h.float() @ w.T).long() * m + b) >> 18
            if i == 0:
                h = h.clamp(0, 63)
        return join((src + h - 128).clamp(0, 255))

    def __call__(self, ids):
        return self.apply(super().codes(ids), ids)

    def apply(self, x, ids):
        y = x.clone()
        box = roi(self.pos[indices(ids)])
        y[box] = self.patch(y[box])
        return y


@t.no_grad()
def run():
    t.manual_seed(7316)
    split = json.loads((ROOT / "split.json").read_text())
    data, labels, names = base.pool()
    meta = json.loads((PREV / "references.json").read_text())
    refs = np.array(meta["ids"]).flatten()
    held = split["test_slots"]
    fit = set(range(480)) - set(held)
    tr = split["train_ids"] + refs[sorted(fit)].tolist()
    te = split["test_ids"] + refs[held].tolist()
    assert set(labels[tr] // 3).isdisjoint(labels[te] // 3)
    assert set(map(family, names[tr])).isdisjoint(map(family, names[te]))
    syn = data[split["test_ids"]]
    x, y, w, h = t.tensor(np.array(boxes(syn.byte().cpu().numpy())), device=D).T
    assert (w > 0).all()
    d = t.arange(48, device=D)
    high = (
        syn[
            t.arange(len(syn), device=D)[:, None, None],
            (y + h * 46 // 100 - 24).clamp(0, 80)[:, None, None] + d[:, None],
            (x + w // 2 - 24).clamp(0, 80)[:, None, None] + d,
        ]
        / 255
    )
    low = blur(high)
    ids = [
        (
            base.themes[k // 8],
            ((k % 2) << 18)
            | (((k % 8) // 2) << 16)
            | ((k * 991 + s * 8179 + 73) & 65535),
        )
        for k in held
        for s in range(8)
    ]
    loc = roi(routing()[indices(ids)])
    truth = data[refs[held]].repeat_interleave(8, 0)[loc] / 255
    raw = predict(Integer(BASE / "model.bin", both_styles=True), ids)
    old = predict(Focus(BASE / "model.bin"), ids)
    report = dict(
        synthetic_faces=len(high),
        test_images=len(ids),
        synthetic={"base": metrics(low, high)},
        generated={
            "base": metrics(raw[loc] / 255, truth),
            "focus_seen": metrics(old[loc] / 255, truth),
        },
    )
    for file in ["synthetic", "shared"]:
        net = SharedInteger(ROOT / (file + ".bin"))
        out = net.apply(raw, ids)
        report["synthetic"][file] = metrics(net.patch((low * 255).round()) / 255, high)
        report["generated"][file] = metrics(out[loc] / 255, truth)
        diff = out - raw
        diff[loc] = 0
        assert not diff.any()
    from context import Context

    cnn = Context().to(D)
    cnn.load_state_dict(t.load(ROOT / "context.pt", map_location=D, weights_only=True))

    def restore(x):
        return (t.cat([cnn(batch) for batch in x.split(64)]) * 255).round() / 255

    restored = raw.clone()
    restored[loc] = restore(raw[loc] / 255) * 255
    report["generated"]["context"] = metrics(restored[loc] / 255, truth)
    report["synthetic"]["context"] = metrics(restore(low), high)
    # Check localization independently of the reference-specific window. Apply
    # the same model at a fixed center and score both inside the original ROI.
    fixed = raw.clone()
    fixed[:, 40:88, 40:88] = restore(raw[:, 40:88, 40:88] / 255) * 255
    report["generated"]["center"] = metrics(fixed[loc] / 255, truth)
    from fit_shared import smooth

    def fine(x):
        x = x[loc] / 255
        e = x - truth
        return (e - smooth(e, 5)).abs().mean((1, 2)).reshape(-1, 8).mean(1) * 255

    gains = fine(raw) - fine(restored)
    report["improved_slots"] = int((gains > 0).sum())
    report["mean_gain_by_scene"] = {
        str(scene): float(gains[i * 24 : i * 24 + 24].mean())
        for i, scene in enumerate([3, 6, 11, 14, 17])
    }
    from concurrent.futures import ThreadPoolExecutor
    import cv2

    cv2.setNumThreads(1)

    def hits(x):
        with ThreadPoolExecutor(8) as p:
            a = np.concatenate(
                list(p.map(boxes, np.array_split(x.byte().cpu().numpy(), 16)))
            )
        return int((a[:, 2] > 0).sum())

    report["detect_held"] = dict(
        base=hits(raw),
        shared=hits(out),
        context=hits(restored),
        center=hits(fixed),
        focus_seen=hits(old),
    )
    # Fixed rows per held scene. Columns repeat in groups of four.
    picks = [i * 8 for i in range(0, len(held), 6)]
    sheet = Image.new("RGB", (16 * 128, 5 * 128))
    for j, x in enumerate([raw, out, restored, old]):
        for k, im in enumerate(rgb(x[picks], [ids[i] for i in picks])):
            sheet.paste(im, ((k % 4 * 4 + j) * 128, k // 4 * 128))
    sheet.save(ROOT / "compare.png")
    ids = sampling.random_ids(100, 54173)
    raw = predict(Integer(BASE / "model.bin", both_styles=True), ids)
    restored = raw.clone()
    loc = roi(routing()[indices(ids)])
    restored[loc] = restore(raw[loc] / 255) * 255
    report["detect_2000"] = dict(
        base=hits(raw), shared=hits(net.apply(raw, ids)), context=hits(restored)
    )
    print(json.dumps(report, indent=2))
    (ROOT / "scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
