"""Measure periodic residuals even when seam contrast is close to one."""

from compare import ROOT, PREV, Integer, m, t, base, predict, json
from learn import smooth


def measure(x):
    # 112x112 interior avoids border padding. Fold high-pass residuals by phase.
    high = (x - smooth(x, 5))[:, 8:-8, 8:-8]
    report = {}
    for k in (4, 8, 16):
        cells = high.reshape(-1, 112 // k, k, 112 // k, k)
        recurring = cells.mean((1, 3))
        rms = recurring.square().mean((1, 2)).sqrt()
        report[k] = dict(
            rms=float(rms.mean()),
            energy=float(
                (rms.square() / high.square().mean((1, 2)).clamp_min(1e-8)).mean()
            ),
        )
    return report


@t.no_grad()
def run():
    ids = m.random_ids(100, 54173)
    raw, _, _ = base.pool()
    report = {"source": measure(raw[:2000])}
    for name, fn in [
        ("experts", Integer(PREV / "model.bin", legacy=True)),
        *(
            (name, Integer(ROOT / (name + ".bin")))
            for name in ["base", "gan", "refined"]
            if (ROOT / (name + ".bin")).exists()
        ),
        ("direct", Integer(ROOT / "model.bin")),
    ]:
        report[name] = measure(predict(fn, ids))
    print(report)
    (ROOT / "pattern.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()