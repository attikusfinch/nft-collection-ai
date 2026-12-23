"""Distil Prism to the TVM VP8L decoder, using only the training split.

Regress a 12-channel spatial field, share its strongest seven channels
across poses with a quantized rank-one factorization, then optimize the
static predictor coefficients for distortion and encoded size. The four
reserved seeds and twelve validation seeds never enter the optimizer.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import heapq
import json
import sys
import numpy as np
from export import differences as residual, CACHE, HERE

sys.path.insert(0, str(HERE.parent / "student"))
import samples

TILES = 256
SCALE = 3.25
LAMBDA = 0.16
table = (
    np.fromfile(samples.ROOT / "prism" / "a" / "model.bin", "u1", 256).astype("i4") - 32
)


def noise(seeds, n):
    s = seeds.astype("i8") & 65535
    z = []
    for k in range(n + 2):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        if k >= 2:
            z.append(table[s >> 24])
    return np.stack(z, -1)


def as_tiles(batch):
    return batch.reshape(-1, 16, 8, 16, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 256, 64)


def grid(arr):
    return arr.reshape(-1, 16, 16, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 128, 128)


def slot(ix):
    return (ix // 240) + (ix % 2) * 8 + (ix % 16 // 8) * 4


def rawfit(train, inp, i, n=12):
    y = as_tiles(train[i, :256]).astype("f4")
    z = noise(inp[i, :256, 1], n).astype("f4")
    a = np.column_stack([np.ones(256, "f4"), z])
    inv = np.linalg.pinv(a.astype("f8")).astype("f4")
    w = inv @ y.mean(2)
    origin = y.mean(0) + (w[0] - y.mean((0, 2)))[:, None]
    for k in range(4):
        e = (z @ w[1:])[:, :, None] + origin
        e.clip(0, 255, out=e)
        e -= y
        origin -= e.mean(0)
        wd = inv @ e.mean(2)
        origin -= (wd[0] - e.mean((0, 2)))[:, None]
        w -= wd
    return w[1:], grid(origin)[0]


def rank(w, scale):
    """Share one vector per position, with a 4-bit gain for every pose."""
    b = w.mean(0)
    for j in range(8):
        g = (w * b).sum(1) / (np.square(b).sum(0) + 1e-7)
        b = (g[:, None] * w).sum(0) / (np.square(g).sum(0) + 1e-7)
    w0, g0 = np.zeros_like(b), np.zeros_like(g)
    losses = np.full(TILES, np.inf, "f4")
    for k in np.arange(8, 14.51, 0.5):
        q = (b * (1024 / (scale * k))).round().clip(-100, 100)
        gain = (
            ((w * q).sum(1) * (1024 / scale) / np.maximum(1, np.square(q).sum(0)))
            .round()
            .clip(0, 15)
        )
        loss = np.square(w - gain[:, None] * q * scale / 1024).mean((0, 1))
        loss += np.square(np.maximum(0, np.sqrt(np.square(q).sum(0)) - 69) * 0.0025)
        take = loss < losses
        losses = np.minimum(losses, loss)
        g0 = np.where(take, gain, g0)
        w0 = np.where(take, q, w0)
    return w0.astype("i2"), g0.astype("i2")


def basis(inp, ix, w, sl):
    return (
        (noise(inp[ix, sl, 1], w.shape[1]).astype("f4") @ w[slot(ix)] + 8) // 16
    ).clip(-128, 127)


def fit_means(train, inp, ix, w, g, initial, scale, iters=4):
    mu = as_tiles(initial).astype("f4")
    if not iters:
        return initial, g
    out = np.empty_like(mu)
    for pos, i in enumerate(ix):
        y = as_tiles(train[i, :256]).astype("f4")
        z = basis(inp, i, w, slice(0, 256))
        p = mu[pos]
        for j in range(iters):
            signal = ((z * g[pos] + 32) // 64) * scale
            residual = (p + signal[:, :, None]).clip(0, 255) - y
            p -= residual.mean(0)
            if j in [0, 1]:
                update = (
                    (residual.mean(2) * z).sum(0)
                    * 64
                    / scale
                    / np.maximum(1, np.square(z).sum(0))
                )
                g[pos] = np.clip(g[pos] - update.round(), 0, 15)
        out[pos] = p
    return grid(out), g


def huffman(weight):
    lengths = np.zeros(len(weight), "i2")
    pending = [(w, [i]) for i, w in enumerate(weight)]
    heapq.heapify(pending)
    while len(pending) > 1:
        a, x = heapq.heappop(pending)
        b, y = heapq.heappop(pending)
        ids = x + y
        lengths[ids] += 1
        heapq.heappush(pending, (a + b, ids))
    return lengths


def dictionary(mu):
    # Estimate symbol costs on a fixed training subset. The three extra
    # symbols are LZ77 copies of length 1, 2 and 3 for row alignment.
    first = quantize(mu[::30], SCALE, LAMBDA, None)
    hist = np.bincount(residual(first).flatten() & 255, minlength=256)
    prob = hist / hist.sum()
    for floor in [0.00006, 0.00012, 0.0002]:
        for a in [0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.02]:
            lens = huffman([*np.maximum(prob, floor), a, a / 2, a])
            if lens[0] == 2 and all(lens[256:] == [6, 7, 6]) and lens.max() <= 14:
                return lens
    raise ValueError("No admissible VP8L prefix tree")


def quantize(x, scale, lam, lens, iters=3):
    t = (x - 128) / scale + 128
    q = t.round().astype("i2")
    for k in range(iters if lam else 0):
        if lens is None:
            hist = np.bincount(residual(q).flatten() & 255, minlength=256)
            lengths = huffman(np.maximum(hist, 0.0002 * hist.sum()))
        else:
            lengths = lens
        cost = lengths.astype("f4") * lam
        for y in range(2):
            for xx in range(2):
                z = np.pad(residual(q), ((0, 0), (0, 1), (0, 1)))
                subs = np.s_[:, y::2, xx::2]
                a = z[:, y : y + 128 : 2, xx : xx + 128 : 2]
                b = z[:, y + 1 : y + 129 : 2, xx : xx + 128 : 2]
                c = z[:, y : y + 128 : 2, xx + 1 : xx + 129 : 2]
                d = z[:, y + 1 : y + 129 : 2, xx + 1 : xx + 129 : 2]

                def loss(s):
                    return (
                        (q[subs] + s - t[subs]) ** 2
                        + cost[(a + s) & 255]
                        + cost[(b - s) & 255]
                        + cost[(c - s) & 255]
                        + cost[(d + s) & 255]
                    )

                base, hi, lo = loss(0), loss(1), loss(-1)
                q[subs] += ((hi < lo) & (hi < base)).astype("i2") - (
                    (lo <= hi) & (lo < base)
                ).astype("i2")
    if lens is None:
        return q
    q[:, ::8, :4] = q[:, 1::8, :4] = ((t[:, ::8, :4] + t[:, 1::8, :4]) * 0.5).round()
    return q


def clamp(q, g):
    """Keep both the raw palette indices and the WebP predictor in range."""
    p = q - residual(q)
    assert p.min() >= 0 and p.max() < 256
    g = g.copy().reshape(-1, 16, 16)
    pred = as_tiles(p)
    lev = as_tiles(q)
    m = np.minimum(
        np.minimum(lev, 255 - lev).min(2),
        np.minimum(pred[:, :, 1:], 255 - pred[:, :, 1:]).min(2),
    )
    g = np.minimum(g, (m // 2).reshape(g.shape))
    corners = p[:, ::8, ::8]
    limit = np.minimum(corners, 255 - corners) // 2
    for k in range(3):
        x = np.pad(g, ((0, 0), (1, 0), (1, 0)))
        total = x[:, 1:, :-1] + x[:, :-1, 1:] + x[:, :-1, :-1]
        bad = total > limit
        if not bad.any():
            break
        frac = np.pad(
            np.minimum(1, limit / np.maximum(total, 1)),
            ((0, 0), (0, 1), (0, 1)),
            constant_values=1,
        )
        g = (
            g
            * np.minimum(
                np.minimum(frac[:, :-1, 1:], frac[:, 1:, :-1]), frac[:, 1:, 1:]
            )
        ).astype("i2")
    assert not bad.any()
    return g.reshape(-1, 256)


def correct(row, before, lens, budget=640):
    # Viterbi on each independent group of eight. Its first residual will
    # be recomputed at mint, so only the seven horizontal lengths matter.
    delta = np.arange(-32, 33, dtype="i2")
    x = delta[None, None, :]
    if before is None:
        a = np.broadcast_to(x, (16, 8, len(delta)))
        b = np.zeros_like(a)
        d = row.reshape(16, 8, 1)
    else:
        w = np.ones((16, 8, 1), "i2")
        w[0, :4] = 2
        a = np.rint(x / (1 + w)).astype("i2")
        b = a - x
        d = (row - before).reshape(16, 8, 1)
    w = np.ones((16, 8, 1), "i2")
    w[0, :4] = 2
    cost = (w * a * a + b * b).astype("f4")
    offsets = d + x
    transitions = lens[(offsets[:, 1:, :, None] - offsets[:, :-1, None, :]) & 255]

    def best(lam):
        dp = cost[:, 0]
        moves = []
        for j in range(7):
            trial = dp[:, None, :] + lam * transitions[:, j]
            moves.append(trial.argmin(2))
            dp = cost[:, j + 1] + trial.min(2)
        act = dp.argmin(1)
        path = [act]
        for m in reversed(moves):
            act = m[np.arange(16), act]
            path.append(act)
        ix = np.stack(path[::-1], 1)[:, :, None]

        def sample(arr):
            return np.take_along_axis(arr, ix, axis=2).reshape(128)

        v = sample(offsets).reshape(16, 8)
        bits = int(lens[np.diff(v, axis=1) & 255].sum())
        return bits, sample(a), sample(b)

    lo, hi = 0, 10
    while best(hi)[0] > budget and hi < 2000:
        hi *= 2
    for _ in range(16):
        m = (hi + lo) / 2
        if best(m)[0] > budget:
            lo = m
        else:
            hi = m
    bits, plus, above = best(hi)
    assert bits <= budget
    row += plus
    if before is not None:
        before += above


def repair(q, lens):
    sizes = lens[residual(q)[:, ::8, :].reshape(-1, 16, 8) & 255][:, :, 1:].sum((1, 2))
    where = np.flatnonzero(sizes > 640)
    for k in where:
        i, y = k // 16, 8 * (k % 16)
        correct(q[i, y], None if y == 0 else q[i, y - 1], lens)
        q[i, y + 1, :4] = q[i, y, :4]
    return len(where)


def train_model():
    plan = samples.inputs()
    np.testing.assert_array_equal(plan, np.load(samples.CACHE / "inputs.npy"))
    train = samples.data()
    fixtures = json.loads((HERE.parent / "fixtures.json").read_text())
    assert hashlib.sha256(train).hexdigest() == fixtures["teacher"]
    assert samples.TRAIN == 256
    # Copy only the training split per pose, keeping peak memory bounded.
    train = train[:, : samples.TRAIN]
    inp = plan[:, : samples.TRAIN]
    weights = np.empty((16, 7, TILES), "i2")
    gains = np.empty((960, TILES), "i2")
    mu = np.empty((960, 128, 128), "f4")
    dense_weights = np.empty((960, 7, TILES), "f4")
    dense_mu = np.empty_like(mu)
    for bank in range(16):
        ids = np.flatnonzero(slot(np.arange(960)) == bank)
        rows = [rawfit(train, inp, i) for i in ids]
        w, images = map(np.stack, zip(*rows))
        dense_weights[ids], dense_mu[ids] = w[:, :7], images
        weights[bank], gains[ids] = rank(w[:, :7].copy(), SCALE)
        mu[ids], gains[ids] = fit_means(
            train, inp, ids, weights, gains[ids], images, SCALE
        )
        print("bank", bank + 1, "of 16", flush=True)
    assert abs(weights).sum(1).max() <= 380
    # Both image formats start with this learned field. Trained intercepts
    # remain unquantized until the selected decoder fits its coefficients.
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(
        CACHE / "field.npz",
        dense_weights=dense_weights,
        dense_mu=dense_mu,
    )
    lens = dictionary(mu)
    frames = []
    repaired = 0
    for i in range(0, len(mu), 20):
        ix = slice(i, i + 20)
        q = quantize(mu[ix], SCALE, LAMBDA, lens)
        g = clamp(q, gains[ix])
        repaired += repair(q, lens)
        gains[ix] = clamp(q, g)
        assert q.min() >= 0 and q.max() <= 255
        sizes = lens[residual(q)[:, ::8, :].reshape(-1, 16, 8) & 255][:, :, 1:].sum(
            (1, 2)
        )
        assert sizes.max() <= 640
        frames.append(q.astype("u1"))
    print("Repaired", repaired, "rows out of", len(mu) * 16)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(
        CACHE / "fit.npz",
        weights=weights.astype("i1"),
        gains=gains.astype("u1"),
        q=np.concatenate(frames),
        lens=lens,
        scale=SCALE,
    )


if __name__ == "__main__":
    train_model()
