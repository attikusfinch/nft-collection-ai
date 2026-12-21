"""Integer reference for the hybrid, including FSQ addressing."""

from train import *
from PIL import Image


def load(path="student.bin"):
    model = []
    with open(path, "rb") as f:
        assert f.read(2048) == table.tobytes()

        def read(shape, dt):
            return t.tensor(
                np.fromfile(f, dt, math.prod(shape)).astype("int64").reshape(shape),
                device=D,
            )

        for g, d, n in spec:
            model.append(
                (
                    read((g, n, d), "i1").float(),
                    read((g, n), "<u4"),
                    read((g, n), "<i8"),
                )
            )
        book = read((16384, 16), "u1").float()
        assert f.read() == b""
    return model, book


model, book = load()


def forward(ids, blend=0):
    group, x = inputs(ids)
    x = (x * 63).round()
    if blend:
        s = t.tensor([s for i, s in ids], device=D)
        for start, shift in [(5, 17), (9, 15)]:
            a = (s >> shift) & 3
            alt = (a + 1 + (s >> 6) % 3) % 4
            k = ((s % 256) * blend + 127) // 255
            x[:, start : start + 4] = (
                F.one_hot(a, 4) * (63 - k[:, None]) + F.one_hot(alt, 4) * k[:, None]
            )
    for j, (w, m, b) in enumerate(model):

        def layer(part, g):
            return (((part @ w[g].T).long() * m[g] + b[g]) >> 18).clamp_min(0)

        if j < 2:
            x = layer(x, 0).clamp_max(63).float()
        else:
            z = t.empty((len(x), 4096), dtype=t.long, device=D)
            for g in range(10):
                use = group == g
                z[use] = layer(x[use], g)
            q = t.minimum(z.reshape(-1, 1024, 4), levels)
            idx = (q[..., 0] << 9) | (q[..., 1] << 6) | (q[..., 2] << 3) | q[..., 3]
    return images(book[idx])


def gallery():
    sample = [
        (i, k * 32768 + ((7317 * k + 57 * i + 12) % 32768))
        for i in [19, 20, 9, 22, 38, 54]
        for k in range(8)
    ]
    for b in [0, 12, 24]:
        p = (
            forward(sample, b)
            .reshape(-1, 8, 128, 128)
            .transpose(1, 2)
            .reshape(-1, 1024)
        )
        Image.fromarray(p.byte().cpu().numpy()).save(f"pilot{b}.png")


def random_ids(n, seed=391):
    rng = np.random.default_rng(seed)
    return [
        (s * 3 + r // 524288, r % 524288)
        for s in scenes
        for r in rng.choice(3 * 524288, n, replace=False).tolist()
    ]


def fixtures():
    ids = [
        (i, (k << 15) + ((i * 1983 + 6337 * k + 1337) & 32767))
        for i in themes
        for k in range(16)
    ]
    ids[0] = (0, 0)
    ids[-1] = (62, 524287)
    Path("keys.json").write_text(json.dumps(ids))
    forward(ids).byte().cpu().numpy().tofile("expected.bin")


def measure():
    res = {}
    y = (training_images() + 1) * 127.5
    ref = t.cat([phi(b) for b in y.split(160)])
    ids = random_ids(2000)
    for ix, s in enumerate(scenes):
        sample = ids[ix * 2000 : (ix + 1) * 2000]
        x = forward(sample)
        feat = t.cat([phi(row) for row in x.split(200)])
        d = (1 - feat @ feat.T).cpu().numpy()
        packing = {str(tau): count(d, tau) for tau in (0.25, 0.30, 0.35, 0.45)}
        nearest = 1 - (feat @ ref.T).amax(1)
        g = t.cat((x.diff(dim=2), x.transpose(1, 2).diff(dim=2))).abs().mean((0, 1))
        a = t.arange(1, 128, device=D) % 4
        res[s] = dict(
            packing=packing,
            nearest=quant(nearest),
            far=int((nearest > 0.30).sum()),
            seam=float(g[a == 0].mean() / g[a == 2].mean()),
        )
    print(sum(r["packing"]["0.3"] for r in res.values()), res[6])
    Path("diversity.json").write_text(
        json.dumps(dict(samples=2000, scenes=res), indent=2)
    )


@t.no_grad()
def score():
    model, pre, text = clip_model()
    pal = json.loads(Path("palettes.json").read_text())
    ids = random_ids(20, 1847)
    x = forward(ids).byte().cpu().numpy()
    hits = {s: 0 for s in scenes}
    imgs = []
    for pixels, (theme, seed) in zip(x, ids):
        light = (seed ^ (seed >> 7) ^ (seed >> 14)) & 3
        rgb = np.array(pal[theme][light], dtype="uint8").reshape(256, 3)[pixels]
        imgs.append(pre(Image.fromarray(rgb)))
    pred = t.cat(
        [
            (model.encode_image(xx.to(D), normalize=True) @ text.T).argmax(1)
            for xx in t.stack(imgs).split(32)
        ]
    )
    for (theme, seed), j in zip(ids, pred.tolist()):
        hits[theme // 3] += int(scenes[j] == theme // 3)
    print("clip", sum(hits.values()))
    Path("clip.json").write_text(
        json.dumps(
            dict(correct=sum(hits.values()), total=len(ids), by_scene=hits), indent=2
        )
    )


if __name__ == "__main__":
    gallery()
    fixtures()
    measure()
    score()
