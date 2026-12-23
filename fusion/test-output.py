"""Tests for native output training and JPEG filter selection. No local data."""

from copy import deepcopy
import torch
import torch.nn.functional as F

from band_loss import BandLoss
from budget import choose
from dct_fit import optimize
from network import Generator, Shape, shifted
from promote import widen_features
from quantize import Packed, calibrate
from recovery import Adjust, recover
from narrow import compact
from refit import allocate, collect
from network import dimensions


def frontier():
    risk = torch.tensor(
        [[0.0, 4.0, 0.0], [1.0, 5.0, 1.0], [2.0, 7.0, torch.inf]], dtype=torch.float64
    )
    cost = torch.tensor([[45, 60, 100], [10, 50, 30], [5, 20, 30]])
    for budget in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0):
        best = choose(risk, cost, budget)
        errors = risk[best, torch.arange(3)]
        assert errors.sum() <= 4 + budget
        if budget == 0:
            assert best.tolist() == [0, 0, 0]
        if budget >= 6:
            assert best.tolist() == [2, 2, 1]


def filters():
    def make(n):
        return Generator(
            Shape(
                z=8,
                channels=(16, 12, 12, n),
                spectrum=(30, 6, 256),
                views=True,
                extra=True,
                deep=True,
                fine=True,
                fine_words=(1, 2, 3, 4),
            )
        ).eval()

    src, dest = make(16), make(24)
    left, right = src.layers[-2], dest.layers[-2]
    idx = widen_features(left, right, 0.5, 8)
    x = torch.randn(8, 12, 16, 16)
    y = torch.tensor([[3, 7, 2, 4, 0, 2]] * len(x))
    with torch.no_grad():
        u, v = left(x, y), right(x, y)
        for a, b in ((u, v), (shifted(u, 8), shifted(v, 8))):
            torch.testing.assert_close(a, b.index_select(1, idx))
    # Band statistics address both high-frequency loss and discontinuity
    # at the aligned block boundary. Inputs are synthetic texture.
    image = torch.rand(4, 3, 256, 256) * 2 - 1
    loss = BandLoss(dest.shape.spectrum)
    assert loss(image, image) == 0
    smooth = F.avg_pool2d(image, 3, 1, 1).requires_grad_(True)
    objective = loss(smooth, image)
    objective.backward()
    assert torch.isfinite(smooth.grad).all() and objective > 0.1
    with torch.no_grad():
        means = calibrate(src, "cpu", batches=3, n=8)
        student = Packed(src, means)
        before = student.layers[-1].w.detach().clone()
        reports = []
        for budget in (0.0, 1.5):
            torch.manual_seed(31)
            fitted = deepcopy(student)
            report = optimize(src, fitted, 2, budget, count=8)
            assert report["rmsMinimum"] <= report["rmsBefore"]
            assert (
                report["rmsAfter"] ** 2
                <= report["rmsMinimum"] ** 2 + budget**2 + 1.0e-6
            )
            rows, _, _ = fitted.layers[-1].discrete()
            assert (rows[before == 0] == 0).all()
            raw = bytearray()
            fitted.layers[-1].write(raw)
            reports.append(report)
        assert reports[1]["costAfter"] <= reports[0]["costAfter"]
        print(
            "Native projection, estimated row cost", *[r["costAfter"] for r in reports]
        )


def calibration(rgb=False, view_codes=1):
    from impact import estimate

    shape = Shape(
        z=8,
        channels=(16, 12, 12, 16),
        spectrum=() if rgb else (28, 6, 256),
        wide=rgb,
        coupled=rgb,
        view_codes=view_codes,
        views=True,
        extra=True,
        deep=True,
        fine=True,
        fine_words=(1, 2, 3, 4),
    )
    g = Generator(shape).eval().requires_grad_(False)
    rng = torch.random.get_rng_state()
    importance = estimate(g, batches=3, count=5)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(importance) == len(g.layers) - 1
    for l, w in zip(g.layers, importance):
        assert w.shape == (l.rows,) and float(w.min()) > 0
        assert abs(float(w.mean()) - 1) < 1e-6
    saved = deepcopy(g.state_dict())
    state = torch.random.get_rng_state()
    means = calibrate(g, "cpu", batches=3, n=8, keep_bn=True)
    assert not g.training
    assert all(torch.equal(v, saved[k]) for k, v in g.state_dict().items())
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(state)
    fresh = deepcopy(g)
    stats = calibrate(fresh, "cpu", batches=3, n=8)
    assert torch.equal(after, torch.random.get_rng_state())
    if view_codes == 1:
        g, means = fresh, stats
    student = Packed(g, means).requires_grad_(False)
    with torch.no_grad():
        compact(student.layers[0], -1)
        for i in range(3):
            stats = collect(g, student, i, batches=2, batch=32)
            layer = student.layers[i + 1]
            report = allocate(layer, stats, 2.0, 0.5, 0.04, 1.0, importance[i])
            assert report["estimate"] <= report["reference"]
            assert report["selectedError"] <= report["initialError"] + 1e-8
            compact(layer, -1)
        before = [layer.discrete() for layer in student.layers]
    copy = deepcopy(student)
    state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    opts = {"face_weight": 2.35} if view_codes > 1 else {}
    report = recover(g, student, 4, batch=6, **opts)
    assert report.get("faceWeight", 0) == opts.get("face_weight", 0)
    assert torch.get_num_threads() == threads
    torch.random.set_rng_state(state)
    assert recover(g, copy, 4, batch=6, **opts) == report
    assert all(torch.equal(a, b) for a, b in zip(student.parameters(), copy.parameters()))
    assert len(report["revertedPositions"]) == len(student.layers)
    changed = 0
    for i, layer in enumerate(student.layers):
        w, b, s = layer.discrete()
        assert torch.equal(w, before[i][0]) and torch.equal(s, before[i][2])
        changed += int((b != before[i][1]).sum())
        # Stress both signs of the projection and any inactive grids.
        block = Adjust(layer)
        with torch.no_grad():
            block.delta.normal_(0, 10000.0)
            block.project(layer)
            w, b, s = layer.discrete()
            raw = bytearray()
            layer.write(raw)
            assert torch.equal(w, before[i][0]) and torch.equal(s, before[i][2])
            if layer.has_words:
                unit = block.units
                width = 0
                for j, group in enumerate(b.split(dimensions(True, True, view_codes), 0)):
                    if j != block.anchor:
                        assert (group >= 0).all() and (group % unit == 0).all()
                        width = width + group.amax(0)
                assert (width <= 255 * unit).all()
    assert changed > 0
    print("Bias-only recovery, adaptive hidden filters and lane range projection OK")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(173)
    frontier()
    filters()
    calibration()
    calibration(rgb=True)
    calibration(view_codes=4)
    calibration(rgb=True, view_codes=4)
