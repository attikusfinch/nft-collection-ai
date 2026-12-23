"""Integer 4x4 transform with 32 simultaneous tiles per TVM word."""
import torch as t


def split(x):
    return x.view(*x.shape[:-2], 32, 4, 32, 4).transpose(-2, -3).reshape(*x.shape[:-2], 1024, 16)


def join(x):
    return x.view(*x.shape[:-2], 32, 32, 4, 4).transpose(-2, -3).reshape(*x.shape[:-2], 128, 128)


def centered(x, bits):
    top = 1 << (bits - 1)
    return x.round().clamp(-top, top - 1)


def outer(inner):
    return 2*inner + inner//2


def axis(a):
    # 5 bits for the inner slope and a 3-bit prediction residual. Fit the
    # pair jointly. Close to the limits a non-nearest inner value is better.
    p = (a[..., 0] - a[..., 3]) * .25
    q = (a[..., 1] - a[..., 2]) * .25
    best = t.full_like(p, float("inf"))
    b, r = p, q
    # Quadratic optimum of the two slopes when the residual saturates.
    peak = centered((q + 2.5*p) / 7.25, 5)
    for target in (q, peak):
        for shift in (0, -1, 1, -2, 2):
            v = centered(target + shift, 5)
            e = centered(p - outer(v), 3)
            loss = (v-q).square() + (outer(v)+e-p).square()
            b = t.where(loss < best, v, b)
            r = t.where(loss < best, e, r)
            best = t.minimum(best, loss)
    curvature = centered((a[..., 0] + a[..., 3] - a[..., 1] - a[..., 2]) * .125, 4)
    return b, r, curvature


def diagonal(raw):
    # The two diagonal signs are represented by mirrored pairs. Diagonal
    # values on the outer, middle and inner corners are 2e, e and floor(e/2).
    cols = (raw[..., :2] - raw[..., 2:].flip(-1))
    c = (cols[..., :2, :] - cols[..., 2:, :].flip(-2)) / 8
    a, b, d = c[..., 0, 0], (c[..., 1, 0] + c[..., 0, 1])*.5, c[..., 1, 1]
    guess = centered((2*a + 2*b + .5*d) / 6.25, 5)
    best = t.full_like(a, float("inf"))
    e = guess
    for shift in (0, 1, -1, 2, -2):
        v = centered(guess+shift, 5)
        loss = (2*v-a).square() + 2*(v-b).square() + (v//2-d).square()
        e = t.where(loss < best, v, e)
        best = t.minimum(best, loss)
    return e


def ac(codes):
    _, x, y, rx, ry, xx, yy, e, u, j, _ = codes.unbind(-1)
    a, b = outer(x) + rx, outer(y) + ry
    x = t.stack((a+xx, x-xx, -x-xx, -a+xx), -1)
    y = t.stack((b+yy, y-yy, -y-yy, -b+yy), -1)
    h = x.new_tensor([1, -1, -1, 1])
    l = x.new_tensor([2, 1, -1, -2])
    f = e//2
    cross = t.stack((2*e, e, -e, -2*e, e, f, -f, -e,
                     -e, -f, f, e, -2*e, -e, e, 2*e), -1)
    r = x.unsqueeze(-2) + y.unsqueeze(-1)
    r += u[..., None, None]*t.outer(l, h) + j[..., None, None]*t.outer(h, l)
    return r.flatten(-2) + cross


def fit_embedding(raw, gain):
    tile = split(raw).view(*raw.shape[:-2], 1024, 4, 4)
    dc = tile.mean((-1, -2)).round().clamp(0, 255)
    x, rx, xx = axis(tile.mean(-2))
    y, ry, yy = axis(tile.mean(-1))
    e = diagonal(tile)
    h = tile.new_tensor([1, -1, -1, 1])
    l = tile.new_tensor([2, 1, -1, -2])
    u = centered((tile @ h @ l)/80, 3)
    j = centered((tile @ l @ h)/80, 2)
    c = t.stack((dc, x, y, rx, ry, xx, yy, e, u, j, gain), -1)
    # The entire activation interval must fit before any permutation of bytes.
    base = dc.unsqueeze(-1)*16 + ac(c)*32 + 2064
    limit = t.minimum((8191-base.amax(-1))//127, base.amin(-1)//128)
    assert limit.min() >= 0
    c[..., -1] = t.minimum(gain, limit)
    return c


def spatial(c, basis, z):
    d = ((z @ basis + 8)/16).floor().clamp(-128, 127)
    dc = (c[:, None, :, 0]*16 + d*c[:, None, :, -1] + 2064)//32
    return join((dc.unsqueeze(-1) + ac(c)[:, None])*2 - 128).clamp(0, 255)
