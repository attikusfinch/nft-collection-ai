"""Jointly train the shared feature MLP and ten spatial predictors with int6 QAT."""

from codec import *
import sys

S = 1 << 18
# Fixed control codes represent two continuous axes. Last lane disambiguates adjacent integers.
v = np.arange(256) / 255
table = np.stack(
    [
        v,
        1 - v,
        abs(2 * v - 1),
        (2 * v - 1) ** 2,
        np.maximum(0, 2 * v - 1),
        np.maximum(0, 1 - 2 * v),
        np.sin(np.pi * v),
        0.02 * (np.arange(256) % 4),
    ],
    1,
)
table = np.rint(table * 63).clip(0, 63).astype("u1")
assert len(np.unique(table, axis=0)) == 256

spec = [(1, 32, 128), (1, 128, 96), (10, 96, 4096)]
keys = [(i, k) for i in themes for k in range(16)]


def inputs(ids):
    i, s = np.array(ids).T
    t0 = i - 3 * (i >= 18)
    slot = s >> 15
    a = (
        np.eye(16)[(t0 // 3) % 2]
        + np.eye(16)[2 + i % 3]
        + np.eye(16)[5 + slot // 4]
        + np.eye(16)[9 + slot % 4]
    )
    x = np.c_[a, table[s % 256] / 63, table[((s >> 8) & 127) * 2] / 63]
    return t.tensor(t0 // 6, device=D), t.tensor(x, device=D, dtype=t.float)


def training_images():
    x, ids, names = pool()
    order = (
        np.array(json.loads(Path("prior.json").read_text()))
        .reshape(60, 32)[:, :16]
        .flatten()
    )
    assert np.all(ids[order] == np.array([i for i, k in keys]))
    return x[order] / 127.5 - 1


def ste(x, step, q):
    return x + q * ((x / step).round() * step - x).detach()


class Layer(nn.Module):
    def __init__(self, n, d, h, center=False):
        super().__init__()
        self.center = center
        self.w = nn.Parameter(t.randn(n, h, d, device=D) * math.sqrt(1.6 / d))
        self.b = nn.Parameter(t.zeros(n, h, device=D))

    def scale(self):
        return (self.w.detach().abs().amax(2) / 31).clamp_min(0.00001)

    def forward(self, x, q, last=False):
        w = ste(self.w, self.scale()[:, :, None], q)
        if self.center:
            x = x - 0.5
        if len(w) == 1:
            y = F.linear(x, w[0], self.b[0])
        else:
            y = t.bmm(x, w.transpose(1, 2)) + self.b[:, None]
        return y if last else ste(y.clamp(0, 1), 1 / 63, q)

    def integer(self, last):
        scale = self.scale()
        w = (self.w / scale[:, :, None]).round().long()
        m = (
            (scale * (levels.repeat(1024) / 63 if last else 1) * S)
            .round()
            .long()
            .clamp_min(1)
        )
        b = (self.b * (levels.repeat(1024) if last else 63) * S + S / 2).round().long()
        if self.center:
            b -= (w.sum(2) * m * 63 + 1) // 2
        assert m.max() < 1 << 20 and b.abs().max() < 1 << 39
        return w, m, b


def export(layers, path="student.bin"):
    with open(path, "wb") as f:
        f.write(table.tobytes())
        for j, l in enumerate(layers):
            for a, dt in zip(l.integer(j == 2), ("i1", "<u4", "<i8")):
                f.write(a.cpu().numpy().astype(dt).tobytes())
        f.write(Path("book.bin").read_bytes())


@t.no_grad()
def targets(y):
    codec = Codec().to(D)
    codec.load_state_dict(t.load("codec.pt", weights_only=True))

    def encode(x):
        return t.cat([codec.encode(tiles(b)) for b in x.split(64)]).flatten(1)

    mid = encode(y)
    g = t.linspace(-1, 1, 128, device=D)
    v, u = t.meshgrid(g, g, indexing="ij")

    def pose(a, b):
        grid = t.stack(
            [
                u + (0.94 * a + 0.7 * b * v + 0.8 * b * u) / 63.5,
                v + (0.91 * b - 0.55 * b * u + 0.8 * b * v) / 63.5,
            ],
            -1,
        )
        return encode(
            (
                F.grid_sample(
                    y[:, None],
                    grid.expand(len(y), -1, -1, -1),
                    padding_mode="border",
                    align_corners=True,
                )[:, 0]
                + a * 0.1 * u
                + b * 0.08 * v
            ).clamp(-1, 1)
        )

    return mid, (pose(1, 0) - pose(-1, 0)) / 2, (pose(0, 1) - pose(0, -1)) / 2


def split():
    # Withhold one scene/coat/direction triple per scene from the spatial prior.
    keep = t.ones((20, 48), device=D)
    keep[t.arange(20, device=D), (t.arange(20, device=D) * 17 + 5) % 48] = 0
    return keep.view(-1, 1)


def fit(steps, holdout=False):
    t.manual_seed(765)
    t.backends.cuda.matmul.allow_tf32 = True
    y = training_images()
    mid, dx, dy = targets(y)
    keep = split() if holdout else t.ones((len(y), 1), device=D)
    layers = nn.ModuleList([Layer(*p, center=i == 2) for i, p in enumerate(spec)])
    with t.no_grad():
        layers[2].w.mul_(0.08)
        layers[2].b.copy_(
            (mid * keep).view(10, 96, -1).sum(1) / keep.view(10, 96, 1).sum(1)
        )
    base = inputs([(i, k << 15) for i, k in keys])[1][:, :16]
    lut = t.tensor(table, device=D).float() / 63
    opt = t.optim.AdamW(layers.parameters(), fused=True, weight_decay=0.0001)
    weight = t.tensor([1, 0.29, 0.29, 0.13], device=D).repeat(1024)
    for it in range(steps):
        q = min(1, max(0, (it / steps - 0.38) / 0.42))
        opt.param_groups[0]["lr"] = (
            0.000006 + 0.0016 * (1 + math.cos(math.pi * it / steps)) / 2
        )
        coord = t.randint(256, (len(y), 2), device=D)
        if it % 3 == 0 or it < steps * 0.10:
            coord.fill_(128)
        a, b = ((coord.float() - 128) / 128).unbind(1)
        target = mid + dx * a[:, None] + dy * b[:, None]
        x = t.cat([base, lut[coord].flatten(1)], 1).reshape(10, 96, 32)
        h = layers[1](layers[0](x, q), q)
        out = layers[2](h, q, True).reshape(-1, 4096)
        err = (out - target) * keep
        loss = ((err.square() + 0.012 * err.abs()) * weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 300 == 0:
            print(it, float(err[:, ::4].detach().abs().mean()) * 255, flush=True)
    export(layers, "held.bin" if holdout else "student.bin")
    return layers


if __name__ == "__main__":
    fit(int(sys.argv[1]), "--holdout" in sys.argv)
