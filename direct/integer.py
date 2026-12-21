"""Six-bit integer generator. Exported words have the same order as in TVM."""

from model import (
    ROOT,
    SPEC,
    OLD_SPEC,
    D,
    S,
    Generator,
    base,
    unfold,
    shuffle,
    t,
    np,
    levels,
    BANKS,
    group,
)
from statistics import NormalDist
import sys


@t.no_grad()
def export(checkpoint, path, psi=1):
    net = Generator()
    net.load_state_dict(t.load(checkpoint, weights_only=True))
    with path.open("wb") as f:
        q = np.array([NormalDist().inv_cdf((i + 0.5) / 256) for i in range(256)])
        np.rint((0.5 + psi * q / 6) * 63).clip(0, 63).astype("u1").tofile(f)
        (net.cond(t.arange(63, device=D)) * 63).round().byte().cpu().numpy().tofile(f)
        for j, layer in enumerate(net.layers):
            scale = layer.scale()
            w = (layer.w / scale[:, :, None]).round().long()
            h = 255 if j == 5 else 63
            m = (scale * h / 63 * S).round().long().clamp_min(1)
            b = (layer.b * h * S + S / 2).round().long() - (w.sum(2) * m * 63 + 1) // 2
            assert m.max() < 1 << 20 and b.abs().max() < 1 << 39 and w.abs().max() <= 31
            for a, dt in zip((w, m, b), ("i1", "<u4", "<i8")):
                a.cpu().numpy().astype(dt).tofile(f)


class Integer:
    def __init__(self, path, legacy=False):
        self.legacy = legacy
        with path.open("rb") as f:

            def read(n, dt="u1"):
                return t.tensor(np.fromfile(f, dt, n).astype("int64"), device=D)

            self.lut = read(256)
            self.cond = read(63 * 32).reshape(63, 32)
            self.layers = [
                (
                    read(g * h * d, "i1").view(g, h, d).float(),
                    read(g * h, "<u4").view(g, h),
                    read(g * h, "<i8").view(g, h),
                )
                for g, (d, h) in zip(BANKS, OLD_SPEC if legacy else SPEC)
            ]
            if legacy:
                self.book = read(16384 * 16).reshape(-1, 16).float()
            assert not f.read(1)

    def codes(self, ids):
        c, s = t.tensor(ids, device=D).T
        groups = group(c)
        z = []
        for _ in range(32):
            s = (1664525 * s + 1013904223) & 0xFFFFFFFF
            z.append(self.lut[s >> 24])
        x = t.cat([t.stack(z, 1), self.cond[c]], 1).float()
        for i, (w, m, b) in enumerate(self.layers):
            if i == 3:
                x = x.view(-1, 4, 4, 64)
            if i == 4:
                x = x.flip((1, 2))
            if i >= 3:
                x = unfold(x)
            if len(w) == 1:
                x = ((x @ w[0].T).long() * m[0] + b[0]) >> 18
            else:
                out = t.empty((*x.shape[:-1], w.shape[1]), device=D, dtype=t.long)
                for bank in range(4):
                    mask = groups == bank
                    out[mask] = ((x[mask] @ w[bank].T).long() * m[bank] + b[bank]) >> 18
                x = out
            if i == 5 and not self.legacy:
                return (
                    x.clamp(0, 255)
                    .float()
                    .view(-1, 16, 16, 8, 8)
                    .transpose(2, 3)
                    .reshape(-1, 128, 128)
                )
            x = x.clamp_min(0)
            if i >= 3:
                x = shuffle(x)
            if i == 4:
                x = x.flip((1, 2))
            if i < 5:
                x = x.clamp_max(63).float()
        return t.minimum(x, levels)

    def __call__(self, ids):
        v = self.codes(ids)
        if not self.legacy:
            return v
        k = (v[..., 0] << 9) | (v[..., 1] << 6) | (v[..., 2] << 3) | v[..., 3]
        return base.images(self.book[k])


if __name__ == "__main__":
    export(
        ROOT / sys.argv[1],
        ROOT / "model.bin",
        float(sys.argv[2]) if len(sys.argv) > 2 else 1.0,
    )
