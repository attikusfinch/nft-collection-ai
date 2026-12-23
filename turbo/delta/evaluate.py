"""Evaluate the shipped Delta weights independently of JS and the TVM."""

import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TURBO = HERE.parent
CACHE = TURBO / "tmp" / "delta"
sys.path.insert(0, str(TURBO / "student"))
from samples import TRAIN, TEST, ROOT, inputs, data  # noqa: E402


def read_model():
    raw = zlib.decompress((HERE / "delta.bin").read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    fixture = json.loads((TURBO / "fixtures.json").read_text())
    assert digest == fixture["deltaModel"] and raw[:6] == b"SCD1" + bytes([13, 48])
    w = np.frombuffer(raw, "i1", 16 * 7 * 256, offset=265).reshape(16, 7, 256)
    g = np.frombuffer(raw, "u1", 960 * 256, offset=28937).reshape(960, 256)
    d = np.frombuffer(raw, "u1", offset=274697).reshape(960, 128, 128)
    q = d.cumsum(2, dtype="u1").cumsum(1, dtype="u1")
    z = np.fromfile(ROOT / "prism" / "a" / "model.bin", "u1", 256).astype("i4") - 32
    return digest, (w.astype("i4"), g.astype("i4"), q, z)


def indices(model, rows, seeds):
    w, g, q, table = model
    state = seeds.astype("i8") & 65535
    z = []
    for k in range(9):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        if k >= 2:
            z.append(table[state >> 24])
    bank = rows // 240 + 8 * (rows % 2) + 4 * (rows % 16 // 8)
    h = ((np.stack(z, -1) @ w[bank] + 8) // 16).clip(-128, 127)
    delta = (h * g[rows, None] + 32) // 64
    delta = delta.reshape(len(rows), -1, 16, 16).repeat(8, 2).repeat(8, 3)
    result = q[rows, None] + delta
    assert result.min() >= 0 and result.max() < 256
    return result.astype("u1")


def luminance(raw):
    return (((raw.astype("i4") - 128) * 13 + 2) // 4 + 128).clip(0, 255).astype("u1")


def pool(x):
    """Mean over an 8x8 window with stride four, as in student/evaluate.py."""
    a = x.reshape(-1, 32, 4, 32, 4).sum((2, 4))
    return (a[:, :-1, :-1] + a[:, 1:, :-1] + a[:, :-1, 1:] + a[:, 1:, 1:]) / 64


def metrics(a, b):
    x, y = a.astype("f4"), b.astype("f4")
    err = x - y
    u, v = pool(x), pool(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    structure = (2 * (pool(x * y) - u * v) + c2) / (
        pool(x * x) + pool(y * y) - u * u - v * v + c2
    )
    ssim = (2 * u * v + c1) / (u * u + v * v + c1) * structure
    return dict(
        mae=np.abs(err).mean((2, 3)),
        mse=np.square(err).mean((2, 3)),
        edges=np.abs(np.diff(err)).mean((2, 3)),
        ssim=ssim.mean((1, 2)),
        baselineVariation=np.abs(np.diff(x, axis=1)).mean((1, 2, 3)),
        studentVariation=np.abs(np.diff(y, axis=1)).mean((1, 2, 3)),
    )


def summarize(rows):
    numbers = {}
    for key in rows[0]:
        values = np.concatenate([x[key].ravel() for x in rows])
        numbers[key] = float(values.mean(dtype="f8"))
        if key == "mae":
            numbers.update(
                maeMax=float(values.max()),
                maeP95=float(np.quantile(values, 0.95)),
                count=values.size,
            )
        if key == "ssim":
            numbers.update(
                ssimMin=float(values.min()), ssimP05=float(np.quantile(values, 0.05))
            )
    numbers["psnr"] = 10 * np.log10(255**2 / numbers["mse"])
    return {k: round(v, 6) for k, v in numbers.items()}


def comparison(ids, prism, delta):
    code = """
    const {render,display}=require('./student/model.cjs');
    for(const [theme,seed] of JSON.parse(require('node:fs').readFileSync(0,'utf8')))
      process.stdout.write(render(theme,seed).map(display));
    """
    raw = subprocess.check_output(
        ["node", "-e", code], cwd=TURBO, input=json.dumps(ids.tolist()).encode()
    )
    compact = np.frombuffer(raw, "u1").reshape(len(ids), 128, 128)
    lut = json.loads((ROOT / "prism" / "palettes.json").read_text())
    canvas = Image.new("RGB", (3 * 132 * 4 + 5 * 16, 5 * 132 + 40 + 16), (24, 25, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for j in range(4):
        for i, name in enumerate(("Prism", "Compact", "Delta")):
            draw.text(
                (16 + j * 412 + i * 132 + 64, 20),
                name,
                font=font,
                anchor="mm",
                fill="#faf8ee",
            )
    for k, (t, s) in enumerate(ids):
        pal = np.array(lut[t], "u1").reshape(4, 256, 3)[(s ^ (s >> 7) ^ (s >> 14)) & 3]
        for i, channel in enumerate((prism, compact, delta)):
            canvas.paste(
                Image.fromarray(pal[channel[k]]),
                (16 + k % 4 * 412 + i * 132, 40 + k // 4 * 132),
            )
    canvas.save(CACHE / "comparison.png")


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    digest, model = read_model()
    ids = inputs()[:, TRAIN:]
    teacher = data()
    fixtures = json.loads((TURBO / "fixtures.json").read_text())
    assert hashlib.sha256(teacher).hexdigest() == fixtures["teacher"]
    checks = [[], []]
    pixels = hashlib.sha256()
    with (CACHE / "evaluation.bin").open("wb") as f:
        for i in range(0, len(ids), 8):
            rows = np.arange(i, i + 8)
            x = teacher[rows, TRAIN:]
            raw = indices(model, rows, ids[rows, :, 1])
            y = luminance(raw)
            checks[0].append(metrics(x[:, :TEST], y[:, :TEST]))
            checks[1].append(metrics(x[:, TEST:], y[:, TEST:]))
            out = raw[:, TEST:].copy()
            pixels.update(out)
            out.tofile(f)
    assert pixels.hexdigest() == fixtures["deltaPixels"]
    results = dict(
        model=digest,
        pixels=pixels.hexdigest(),
        test=summarize(checks[0]),
        edition=summarize(checks[1]),
    )
    print(json.dumps(results, indent=2))
    ii = np.arange(20) * 48 + np.arange(20) * 19 % 48
    comparison(
        ids[ii, -1],
        teacher[ii, -1],
        luminance(indices(model, ii, ids[ii, -1:, 1])[:, 0]),
    )
    (CACHE / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
