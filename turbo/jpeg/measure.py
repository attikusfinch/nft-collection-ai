"""Decode the fitted color projections and score the actual JPEG files.

Calculate RGB and SSIM after applying the teacher's color palette. This is
a file-level comparison, separate from the grayscale decoder metrics.
"""

from io import BytesIO
import hashlib
import json
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from codec import dc_scan, scan
from train import latent, RGB, CACHE, HERE

sys.path.insert(0, str(HERE.parent / "delta"))
import evaluate as evaluation
from samples import inputs, data, TRAIN, TEST, ROOT


def parse():
    raw = zlib.decompress((HERE / "jpeg.bin").read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    assert (
        digest == json.loads((HERE.parent / "fixtures.json").read_text())["jpegModel"]
    )
    assert raw[:4] == b"SCJ2"
    weights = np.frombuffer(raw, "i1", 2580480, offset=4).reshape(960, 7, 384)
    bias = np.frombuffer(raw, "i1", 368640, offset=2580484).reshape(960, 384)
    adjust = np.frombuffer(raw, "i1", 11520, offset=2949124).reshape(960, 4, 3)
    headers = np.frombuffer(raw, "u1", 109440, offset=2960644).reshape(60, 4, 456)
    sizes = np.frombuffer(raw, "<u2", 960, offset=3070084)
    off = np.cumsum(np.concatenate(([3072004], sizes)))
    assert off[-1] == len(raw)
    ends = [raw[i:j] for i, j in zip(off, off[1:])]
    return digest, (weights, bias, adjust, headers, ends)


def render(net, pos, seeds):
    weights, bias, adjust, heads, ends = net
    light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
    dc = bias[pos].astype("i4") + ((latent(seeds, 7) @ weights[pos] + 64) // 128)
    result = []
    for coef, level in zip(dc, light):
        scans = [heads[pos // 16, level].tobytes()]
        for i, part in enumerate((coef[:256], coef[256:320], coef[320:])):
            if i:
                scans.append(scan(i + 1, False))
            scans.append(dc_scan(part + adjust[pos, level, i]))
        result.append(b"".join(scans) + ends[pos])
    return result


def rgb_luma(x):
    rgb = x.astype("i4")
    return (
        (299 * rgb[..., 0] + 587 * rgb[..., 1] + 114 * rgb[..., 2] + 500) // 1000
    ).astype("u1")


def describe(records):
    averaged = evaluation.summarize([r[0] for r in records])
    errors = np.concatenate([r[1] for r in records])
    return dict(
        luminance=averaged,
        rgb={
            "mae": round(float(errors[:, 0].mean()), 6),
            "maeP95": round(float(np.quantile(errors[:, 0], 0.95)), 6),
            "maeMax": round(float(errors[:, 0].max()), 6),
            "max": int(errors[:, 2].max()),
            "psnr": round(float(10 * np.log10(255**2 / errors[:, 1].mean())), 6),
        },
    )


def compare(expected, actual):
    a = rgb_luma(expected)
    b = rgb_luma(actual)
    err = np.abs(expected.astype("i4") - actual)
    metrics = evaluation.metrics(a[None], b[None])
    axis = (1, 2, 3)
    return metrics, np.stack(
        [err.mean(axis), np.square(err).mean(axis), err.max(axis)], 1
    )


def contact(images, path, columns=4, labels=("Prism", "Delta", "JPEG")):
    # The spacing separates examples, not the different models of one input.
    nrows = (len(images) + columns - 1) // columns
    size = 128
    group = 3 * (size + 4)
    sheet = Image.new(
        "RGB",
        (group * columns + 16 * (columns + 1), nrows * (size + 4) + 50),
        "#17191e",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i in range(columns):
        for j, name in enumerate(labels):
            draw.text(
                (16 + i * (group + 16) + 64 + j * (size + 4), 20),
                name,
                font=font,
                anchor="mm",
                fill="#fcf8ef",
            )
    for k, row in enumerate(images):
        for j, img in enumerate(row):
            sheet.paste(
                Image.fromarray(img),
                (
                    16 + k % columns * (group + 16) + j * (size + 4),
                    38 + k // columns * (size + 4),
                ),
            )
    sheet.save(path)


def audit(load=parse, decode=render, variant="jpeg", output=CACHE):
    output.mkdir(exist_ok=True, parents=True)
    fixtures = json.loads((HERE.parent / "fixtures.json").read_text())
    model, net = load()
    delta_model, delta = evaluation.read_model()
    teacher = data()
    assert hashlib.sha256(teacher).hexdigest() == fixtures["teacher"]
    plan = inputs()[:, TRAIN:, 1]
    queue = json.loads((ROOT / "prism" / "queue.json").read_text())
    digest = hashlib.sha256()
    pixels = set()
    selected = set(np.arange(20) * 48 + np.arange(20) * 19 % 48)
    gallery = []
    worst = []
    reports = {key: {variant: [], "delta": []} for key in ["test", "edition"]}
    for o, row in enumerate(queue):
        supplied = {}
        for slot in range(16):
            pos = o * 16 + slot
            seeds = plan[pos]
            images = decode(net, pos, seeds)
            actual = []
            for k, picture in enumerate(images):
                with Image.open(BytesIO(picture)) as im:
                    assert im.format == "JPEG" and im.size == (128, 128)
                    assert im.info.get("progressive") and im.mode == "RGB"
                    rgb = np.array(im)
                actual.append(rgb)
                if k >= TEST:
                    pixels.add(hashlib.sha256(rgb).digest())
                    supplied[int(seeds[k])] = picture
            actual = np.stack(actual)
            light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
            lut = RGB[o].astype("u1")
            expected = lut[light[:, None, None], teacher[pos, TRAIN:]]
            idx = evaluation.indices(delta, np.array([pos]), seeds[None])[0]
            baseline = lut[light[:, None, None], evaluation.luminance(idx)]
            for group, sl in (("test", slice(0, TEST)), ("edition", slice(TEST, None))):
                for name, frame in ((variant, actual), ("delta", baseline)):
                    reports[group][name].append(compare(expected[sl], frame[sl]))
            if pos in selected:
                gallery.append(
                    tuple(x[-1].copy() for x in (expected, baseline, actual))
                )
            errors = reports["test"][variant][-1][1][:, 0]
            i = int(errors.argmax())
            worst.append(
                (
                    float(errors[i]),
                    o,
                    int(seeds[i]),
                    tuple(x[i].copy() for x in (expected, baseline, actual)),
                )
            )
        for seed in row:
            digest.update(supplied[seed])
        if (o + 1) % 10 == 0:
            print("Evaluated", o + 1, "themes", flush=True)
    assert len(pixels) == 3840 and digest.hexdigest() == fixtures[variant + "Images"]
    result = dict(
        model=model,
        deltaModel=delta_model,
        uniqueRGB=len(pixels),
        sha256=digest.hexdigest(),
    )
    for group, nets in reports.items():
        result[group] = {k: describe(v) for k, v in nets.items()}
    labels = ("Prism", "Delta", variant.upper())
    contact(gallery, output / "comparison.png", labels=labels)
    worst.sort(key=lambda row: -row[0])
    contact([x[-1] for x in worst[:8]], output / "worst.png", labels=labels)
    result["worst"] = [
        {"theme": o if o < 15 else o + 3, "seed": seed, "mae": round(score, 6)}
        for score, o, seed, _ in worst[:8]
    ]
    (output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    for group in reports:
        for key, r in result[group].items():
            print(group, key, r["rgb"], "SSIM", r["luminance"]["ssim"])


if __name__ == "__main__":
    audit()
