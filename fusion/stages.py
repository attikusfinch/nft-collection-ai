"""Re-run FP32 and quantized inference on the six original prompts and 16 W5 mints.

Requires only the model files and local TVM runs, never a teacher or a
landmark network. All images in the comparison are full frames. There are
no retouches, retries, or substitutions of a more attractive seed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from evaluate import model_of, expand
from vocabulary import CACHE, HERE


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def replay(weights, source, verify=False):
    torch.set_num_threads(1)
    model = model_of(weights, "cpu")
    teacher = model_of(source, "cpu")
    meta = read(weights.with_suffix(".json"))
    assert teacher.sha == meta["sourceSHA256"]
    assert model.dim == teacher.dim and model.size == teacher.size
    assert model.extra and teacher.extra
    root = CACHE / "stages" / model.sha
    root.mkdir(exist_ok=True, parents=True)
    panels = read(HERE / "benchmarks/faces.json")
    assert digest(HERE / "benchmarks/faces.png") == panels["pngSHA256"]
    manifest = dict(model=model.sha, source=teacher.sha, side=model.size)
    for kind in ("getter", "wallet"):
        signed = kind == "wallet"
        folder = CACHE / ("parity" if signed else "faces") / model.sha
        batch = read(folder / ("orders.json" if signed else "examples.json"))
        rows = batch["rows" if signed else "examples"]
        assert batch["model"] == model.sha
        if signed:
            assert batch["source"] == teacher.sha and len(rows) == 16
        else:
            assert len(rows) == len(panels["cases"]) == 6
            for record, case in zip(rows, panels["cases"]):
                assert record["seed"] == case["seed"] and record["labels"] == case["labels"]
        labels = torch.tensor([r["labels"] for r in rows])
        noise = expand([int(r["seed"]) for r in rows], model.dim, "cpu")
        original = teacher(noise, labels).permute(0, 2, 3, 1).numpy()
        integer = model(noise, labels).permute(0, 2, 3, 1).numpy()
        result = []
        for i, row in enumerate(rows):
            file = folder / row["file"]
            if signed:
                assert int(row["seed"]) & 4095 == i
                assert digest(file) == row["expected"] == row["actual"]
            else:
                assert digest(file) == row["sha256"]
            with Image.open(file) as im:
                assert im.size == (model.size, model.size)
                assert im.format == ("JPEG" if model.spectrum else "WEBP")
                actual = np.asarray(im.convert("RGB"))
            np.testing.assert_array_equal(integer[i], actual)
            name = f"{kind}-{i:02}"
            before = root / (name + ".png")
            after = root / (name + file.suffix)
            if verify:
                with Image.open(before) as img:
                    np.testing.assert_array_equal(original[i], np.asarray(img))
                assert file.read_bytes() == after.read_bytes()
            else:
                Image.fromarray(original[i]).save(before)
                after.write_bytes(file.read_bytes())
            diff = np.abs(original[i].astype(np.int16) - actual)
            result.append(dict(labels=row["labels"], seed=row["seed"], text=row["text"],
                               floatFile=before.name, floatHash=digest(before),
                               tvmFile=after.name, tvmHash=digest(after),
                               mae=round(float(diff.mean()), 5), differentPixels=0))
        manifest[kind] = result
        print(kind, len(rows), "TVM images decoded identically to integer inference, FP32 MAE",
              round(float(np.mean([r["mae"] for r in result])), 3))
    index = root / "replay.json"
    if verify:
        assert read(index) == manifest
    else:
        index.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=HERE / "model.bin")
    ap.add_argument("--source", type=Path, default=HERE / "generator.pt")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    replay(args.model, args.source, args.verify)
