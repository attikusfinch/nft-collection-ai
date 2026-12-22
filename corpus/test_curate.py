"""Tests and calibration for curate.py.

    python -m pytest corpus/test_curate.py -q      # tests
    python corpus/test_curate.py                    # calibration report

Real frames come from ../pool.npz (luminance only, replicated to RGB);
pool ids: theme = id // 3, coat = id % 3 (0 white, 1 black, 2 tabby),
ids 9..11 are the moon scene.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curate as C  # noqa: E402

POOL = Path(__file__).resolve().parent.parent / "pool.npz"


def _rgb(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.repeat(g[..., None], 3, -1))


def _load():
    if not POOL.exists():
        pytest.skip("pool.npz not found")
    z = np.load(POOL)
    return z["x"], z["ids"]


@pytest.fixture(scope="module")
def pool():
    return _load()


@pytest.fixture(scope="module")
def sample(pool):
    x, ids = pool
    idx = np.random.default_rng(7).choice(len(x), 600, replace=False)
    return x[idx], ids[idx]


# ---------------------------------------------------------------- transforms

_rng = np.random.default_rng(11)


def shift(a, dx, dy):
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (128, 128), borderMode=cv2.BORDER_REFLECT)


def lut(a, f):
    return np.clip(f(a.astype(np.float32)), 0, 255).astype(np.uint8)


def jpeg(a, q):
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)


DUPS = {
    "mirror": lambda a: np.ascontiguousarray(a[:, ::-1]),
    "shift3": lambda a: shift(a, 3, -2),
    "shift6": lambda a: shift(a, 6, 4),
    "shift8": lambda a: shift(a, -8, 2),
    "brighter": lambda a: lut(a, lambda v: v + 25),
    "darker": lambda a: lut(a, lambda v: v * 0.7),
    "gamma0.7": lambda a: lut(a, lambda v: 255 * (v / 255) ** 0.7),
    "gamma1.5": lambda a: lut(a, lambda v: 255 * (v / 255) ** 1.5),
    "contrast": lambda a: lut(a, lambda v: (v - 128) * 1.3 + 128),
    "jpeg60": lambda a: jpeg(a, 60),
    "noise": lambda a: lut(a, lambda v: v + _rng.normal(0, 6, v.shape)),
    "blur": lambda a: cv2.GaussianBlur(a, (0, 0), 1.0),
    "mirror+shift+dark": lambda a: lut(shift(np.ascontiguousarray(a[:, ::-1]), 5, -4), lambda v: v * 0.8),
}


# ---------------------------------------------------------------- analyze


def test_analyze_contract(sample):
    x, _ = sample
    for g in x[:20]:
        r = C.analyze(_rgb(g))
        assert set(r) == {"face", "box", "quality", "defects"}
        assert isinstance(r["face"], bool)
        assert isinstance(r["box"], list) and len(r["box"]) == 4
        assert all(isinstance(v, int) for v in r["box"])
        bx, by, bw, bh = r["box"]
        if r["face"]:
            assert bw > 0 and bh > 0 and bx >= 0 and by >= 0 and bx + bw <= 128 and by + bh <= 128
        else:
            assert r["box"] == [0, 0, 0, 0]
        assert isinstance(r["quality"], float) and 0.0 <= r["quality"] <= 1.0
        assert isinstance(r["defects"], list) and set(r["defects"]) <= set(C.DEFECTS)


def test_analyze_rejects_bad_input():
    with pytest.raises(TypeError):
        C.analyze(np.zeros((128, 128, 3), np.float32))
    with pytest.raises(ValueError):
        C.analyze(np.zeros((64, 64, 3), np.uint8))


def test_gray_and_rgb_agree(sample):
    g = sample[0][0]
    assert C.analyze(g) == C.analyze(_rgb(g))


def test_threads_match_serial_and_cascade_is_thread_local(sample):
    x, _ = sample
    imgs = [_rgb(g) for g in x[:64]]
    serial = [C.analyze(a) for a in imgs]
    with ThreadPoolExecutor(8) as ex:
        threaded = list(ex.map(C.analyze, imgs))
    assert threaded == serial

    seen = []

    def grab():
        C.analyze(imgs[0])
        seen.append(id(C._local.cascades))

    ts = [threading.Thread(target=grab) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(seen)) == 3


def test_synthetic_gross_defects(pool):
    x, _ = pool
    g = x[100]
    cases = {
        "black": (g * 0.1).astype(np.uint8),
        "white": np.clip(g.astype(int) + 240, 0, 255).astype(np.uint8),
        "blank": np.full((128, 128), 120, np.uint8),
        "blurry": cv2.GaussianBlur(g, (0, 0), 3.0),
        "border": cv2.copyMakeBorder(cv2.resize(g, (112, 112)), 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255),
    }
    letterbox = cv2.copyMakeBorder(cv2.resize(g, (128, 96)), 16, 16, 0, 0, cv2.BORDER_CONSTANT, value=0)
    for want, img in list(cases.items()) + [("border", letterbox)]:
        r = C.analyze(_rgb(img))
        assert want in r["defects"], (want, r)
        assert r["quality"] < 0.5, (want, r)
    assert C.analyze(_rgb(g))["defects"] == []


def test_curated_pool_rarely_flagged(sample):
    x, ids = sample
    res = [C.analyze(_rgb(g)) for g in x]
    flagged = np.array([bool(r["defects"]) for r in res])
    q = np.array([r["quality"] for r in res])
    assert flagged.mean() < 0.03
    # Dark coats and the moon scene are not penalised wholesale.
    dark = ids % 3 == 1
    moon = (ids >= 9) & (ids <= 11)
    assert flagged[dark].mean() < 0.03 and flagged[moon].mean() < 0.03
    assert np.median(q[dark]) > 0.5 and np.median(q[moon]) > 0.5
    assert np.median(q[dark]) > np.median(q) - 0.15
    # Faces are found on a good share of every coat, including black cats.
    face = np.array([r["face"] for r in res])
    for coat in range(3):
        assert face[ids % 3 == coat].mean() > 0.35


def test_quality_orders_blur(sample):
    x, _ = sample
    for g in x[:30]:
        q0 = C.analyze(g)["quality"]
        q1 = C.analyze(cv2.GaussianBlur(g, (0, 0), 1.5))["quality"]
        assert q1 < q0


# ---------------------------------------------------------------- descriptor


def test_descriptor_contract(sample):
    g = sample[0][0]
    v = C.descriptor(_rgb(g))
    assert v.dtype == np.float32 and v.ndim == 1 and v.shape == (C.DIM,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4
    assert np.array_equal(v, C.descriptor(_rgb(g)))
    assert np.allclose(v, C.descriptor(g), atol=1e-5)  # gray input == neutral RGB
    color = _rgb(g).copy()
    color[..., 0] = np.clip(color[..., 0].astype(int) + 40, 0, 255)
    assert abs(float(np.linalg.norm(C.descriptor(color))) - 1.0) < 1e-4


# ---------------------------------------------------------------- dedup


def test_dedup_empty_and_exact():
    d = C.Dedup()
    a = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    assert d.match(a) is None
    d.add(a, "k")
    key, sim = d.match(a)
    assert key == "k" and isinstance(sim, float) and sim > 0.99
    assert len(d) == 1


def test_dedup_catches_synthetic_copies(sample):
    x, _ = sample
    base = x[:200]
    d = C.Dedup()
    for i, g in enumerate(base):
        d.add(_rgb(g), i)
    for name, f in DUPS.items():
        hits = 0
        for i, g in enumerate(base):
            m = d.match(_rgb(f(g)))
            # Pool frames can have real near-identical siblings: accept those.
            if m is not None and (m[0] == i or d.best(_rgb(g))[0] == m[0] or m[1] >= 0.97):
                hits += 1
        assert hits / len(base) >= 0.99, (name, hits)


def test_dedup_no_false_matches_across_themes(pool):
    x, ids = pool
    rng = np.random.default_rng(3)
    themes = ids // 3
    held = rng.choice(np.unique(themes), 6, replace=False)
    idx_in = np.where(~np.isin(themes, held))[0]
    idx_out = rng.choice(np.where(np.isin(themes, held))[0], 300, replace=False)
    d = C.Dedup()
    for i in idx_in:
        d.add(_rgb(x[i]), int(i))
    false = [(int(i), d.match(_rgb(x[i]))) for i in idx_out]
    false = [f for f in false if f[1] is not None]
    assert not false, false


def test_dedup_threads(sample):
    x, _ = sample
    d = C.Dedup()

    def work(i):
        d.add(_rgb(x[i]), i)
        return d.match(_rgb(DUPS["shift6"](x[i])))

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(work, range(100)))
    assert len(d) == 100 and all(r is not None for r in res)


def test_speed(pool):
    x, _ = pool
    imgs = [_rgb(g) for g in x[:2000]]
    t = time.perf_counter()
    for a in imgs[:100]:
        C.analyze(a)
    assert (time.perf_counter() - t) / 100 < 0.08
    d = C.Dedup()
    for i, a in enumerate(imgs):
        d.add(a, i)
    t = time.perf_counter()
    for a in imgs[:200]:
        d.match(DUPS["shift3"](a))
    assert (time.perf_counter() - t) / 200 < 0.02


# ---------------------------------------------------------------- report


def report():
    x, ids = _load()
    imgs = [_rgb(g) for g in x]
    n = len(imgs)
    print(f"pool.npz: {n} frames")

    t = time.perf_counter()
    for a in imgs[:300]:
        C.analyze(a)
    serial = (time.perf_counter() - t) / 300
    t = time.perf_counter()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(C.analyze, imgs))
    threaded = (time.perf_counter() - t) / n
    print(f"analyze: {serial * 1e3:.1f} ms serial, {threaded * 1e3:.1f} ms/frame with 8 threads")
    from collections import Counter

    print("defects:", dict(Counter(d for r in res for d in r["defects"])))
    face = np.array([r["face"] for r in res])
    q = np.array([r["quality"] for r in res])
    print("face rate by coat (white, black, tabby):", [round(float(face[ids % 3 == c].mean()), 3) for c in range(3)])
    print("quality quantiles 1/5/25/50/75/95%:", np.quantile(q, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95]).round(3))

    t = time.perf_counter()
    for a in imgs[:500]:
        C.descriptor(a)
    print(f"descriptor: {(time.perf_counter() - t) / 500 * 1e3:.2f} ms")

    d = C.Dedup()
    cross, dups = [], 0
    t = time.perf_counter()
    for i, a in enumerate(imgs):
        b = d.best(a)
        if b is not None and ids[b[0]] != ids[i]:
            cross.append(b[1])
        if b is not None and b[1] >= d.threshold:
            dups += 1
        else:
            d.add(a, i)
    dt = time.perf_counter() - t
    print(f"greedy pass, one index: {dt:.1f} s, kept {len(d)}, pool near-duplicates {dups}")
    if cross:
        print("best score when nearest is another theme, 50/99/100%:", np.quantile(cross, [0.5, 0.99, 1]).round(3))

    full = C.Dedup()
    for i, a in enumerate(imgs):
        full.add(a, i)
    idx = np.random.default_rng(0).choice(n, 300, replace=False)
    for name, f in DUPS.items():
        s = np.array([full.best(f(imgs[i]))[1] for i in idx])
        print(f"  {name:18s} min {s.min():.3f}  p1 {np.quantile(s, 0.01):.3f}  median {np.median(s):.3f}")
    print("threshold", C.DUP_THRESHOLD)


if __name__ == "__main__":
    report()