"""Fit a spatially shared, byte-parallel projection with pose-dependent gains.

A bank covers 60 poses. The luma weights are quadratic in the row-pair
index. Two additions generate the next row pair for a whole vector. Two
chroma channels share a second field with independent signed gains.
"""

import numpy as np

Q = 22
Y = (1, -1, -1, 1)
UV = (-1, 1, 1)
RADIUS = 1015  # 32 * RADIUS fits around 32896 in one unsigned 16-bit lane
VAR = 12.9**2


def bank(i):
    return (i // 240) * 4 + ((i >> 3) & 1) * 2 + (i & 1)


def by_bank(a):
    return np.stack([a[bank(np.arange(960)) == k] for k in range(16)])


def curves(signs):
    # These are the eight possible settings of the three shifted masks
    # when each mask selects the same gain for all bits of an activation.
    bits = (np.arange(8)[:, None] >> np.arange(3)[::-1]) & 1
    if signs == Y:
        bits = np.column_stack([np.ones(8, "i4"), bits])
    shifts = np.arange(len(signs))
    den = 1 << shifts[-1]
    coeff = bits * signs
    steps = coeff @ (den >> shifts)
    v = np.arange(256)
    table = (v[:, None] >> shifts) @ coeff.T
    order = steps.argsort()
    loss = np.var(table - v[:, None] * steps / den, axis=0) + (steps / den) ** 2 / 12
    return steps[order], den, loss[order], table[:, order].T.astype("i4")


def fit_basis(field, chroma):
    # Fit one common direction per location by least squares, alternating
    # the per-pose slopes and the polynomial that generates the direction.
    x = np.arange(8)
    design = np.stack([np.ones(8), x, x * (x - 1) / 2], axis=1)
    y = by_bank(field.transpose(0, 2, 1)).reshape(16, 60, 8, 32, 7) * (8 / Q)
    direction = np.linalg.svd(y.transpose(0, 2, 3, 1, 4), full_matrices=False)[2][
        ..., 0, :
    ]
    direction *= np.where(direction[..., 5, None] >= 0, 1, -1)
    for _ in range(12):
        gains = (y * direction[:, None]).sum(-1) / np.maximum(
            1e-10, np.square(direction).sum(-1)[:, None]
        )
        gram = np.einsum("bhi,hj,hk->bijk", np.square(gains).sum(1), design, design)
        moment = np.einsum("bhik,hj->bijk", (y * gains[..., None]).sum(1), design)
        poly = np.linalg.solve(gram, moment)
        direction = np.einsum("hj,bijk->bhik", design, poly)
    scale = np.percentile(abs(gains), 85, axis=(1, 2))
    direction *= scale[:, None, :, None]
    poly *= scale[:, :, None, None]
    steps, den, noise, _ = curves(Y)
    best = np.full((16, 32), np.inf)
    abc = np.zeros_like(poly)
    for level in np.linspace(steps[-1] * 0.47, steps[-1] * 1.11, 38):
        # Round curvature first. Refit slope and intercept with curvature fixed.
        k = den * 256 / level
        c = np.rint(poly * k)
        rest = direction * k - design[None, :, 2, None, None] * c[:, None, :, 2, :]
        c[:, :, 1] = np.rint(np.einsum("h,bhik->bik", (x - 3.5) / 42, rest))
        c[:, :, 0] = np.rint(rest.mean(1) - 3.5 * c[:, :, 1])
        candidate = np.einsum("hj,bijk->bhik", design, c)
        cost = distortion(y, candidate, steps, den, noise).mean((1, 2))
        cost[abs(candidate).sum(-1).max(1) > RADIUS] = np.inf
        abc[cost < best] = c[cost < best]
        best = np.minimum(cost, best)
    assert np.isfinite(best).all()

    u = by_bank(chroma.transpose(0, 2, 1)).reshape(16, 120, 64, 7) / 128
    direction = np.linalg.svd(u.transpose(0, 2, 1, 3), full_matrices=False)[2][
        ..., 0, :
    ]
    direction *= np.where(direction[..., 5, None] >= 0, 1, -1)
    steps, den, noise, _ = curves(UV)
    best = np.full((16, 64), np.inf)
    uv = np.zeros_like(direction)
    for scale in range(32, 480, 8):
        c = np.rint(direction * scale)
        cost = distortion(u, c, steps, den, noise).mean(1)
        cost[abs(c).sum(-1) > RADIUS] = np.inf
        uv[cost < best] = c[cost < best]
        best = np.minimum(cost, best)
    assert np.isfinite(best).all()
    return np.concatenate(
        [abc.transpose(0, 2, 1, 3), uv.reshape(16, 2, 32, 7)], axis=1
    ).astype("i4")


def distortion(target, mat, steps, den, noise):
    v = mat[:, None] / (256 * den)
    xx = np.maximum(np.square(v).sum(-1), 1e-8)
    xy = (target * v).sum(-1)
    # The target energy is common to all candidates. Include the
    # expected rounding error of the signed shifts in the comparison.
    result = np.inf
    for n, e in zip(steps, noise):
        result = np.minimum(result, VAR * (n * xx - 2 * xy) * n + e)
    return result


def expand(m):
    a, b, c, u, v = m
    h = np.arange(8)[:, None, None]
    y = (a + h * b + h * (h - 1) // 2 * c).reshape(256, 7)
    w = np.vstack((y, u, v))
    assert abs(w).sum(-1).max() <= RADIUS
    return w


def response(x, masks, base, signs):
    acc = base + x if signs == Y else base.copy()
    for k, s in enumerate(signs[-3:]):
        acc = acc + s * ((x >> (k + len(signs) - 3)) & masks[k])
    return acc


def calibrate(x, target, signs, weight=None):
    # First fit a scalar gain per location. Refine the selected gain
    # separately per *bit* using coordinate descent. The updated masks
    # have the same TVM cost as simple bit shifts and a scalar gain.
    table = curves(signs)[3]
    ix = np.arange(x.shape[1])
    all_values = table[:, x]
    err = target[None] - all_values
    weights = np.ones_like(target) if weight is None else weight
    count = weights.sum(0)
    bias = np.rint((err * weights).sum(1) / count).astype("i4")
    best = (np.square(err - bias[:, None]) * weights).sum(1).argmin(0)
    base = bias[best, ix]
    pred = all_values[best, :, ix].T
    matrix = table[best][:, 1 << np.arange(8)].T.copy()
    residual = target - pred
    for j in [*range(8), *range(6, -1, -1)]:
        bit = (x >> j) & 1
        freq = (bit * weights).sum(0)
        total = (residual * weights).sum(0)
        active = (residual * bit * weights).sum(0)
        diff = np.unique(table[:, 1 << j])[:, None] - matrix[j]
        intercept = np.rint((total - diff * freq) / count).astype("i4")
        score = (
            freq * diff**2
            - 2 * active * diff
            + count * intercept**2
            - 2 * (total - freq * diff) * intercept
        )
        k = score.argmin(0)
        better = score[k, ix] < count * base**2 - 2 * total * base - 1e-4
        step = np.where(better, diff[k, ix], 0)
        matrix[j] += step
        base = np.where(better, intercept[k, ix], base)
        residual -= step * bit
    masks = np.zeros((3, len(ix)), "i4")
    for j in range(8):
        code = (table[:, 1 << j, None] == matrix[j]).argmax(0)
        # Coefficients for the three optional planes have distinct signed
        # powers of two. The low bits may admit equivalent mask encodings.
        for k in range(3):
            shift = j - (k + len(signs) - 3)
            if shift >= 0:
                codes = np.arange(8)
                val = (1 << j) if signs == Y else 0
                for t in range(3):
                    val = val + signs[t - 3] * ((1 << j) >> (t + len(signs) - 3)) * (
                        (codes >> (2 - t)) & 1
                    )
                original = (val[:, None] == table[code, 1 << j]).argmax(0)
                masks[k] |= ((original >> (2 - k)) & 1) << shift
    assert np.allclose(target - residual + base, response(x, masks, base, signs))
    return masks, base
