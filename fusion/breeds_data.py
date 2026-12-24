"""Teacher examples in which every coat has four distinct cats.

The breed, pattern and eye colour are written into the prompt, so the
generator is trained on a known variant instead of guessing it. At mint two
latent signs pick the variant. A buyer only ever chooses the coat.
"""
import argparse
import gc
import json
from pathlib import Path
import tempfile

import numpy as np

from teacher_data import encode, render, sheet, teacher, torch
from vocabulary import CACHE, VIEWS, WORLD
from wardrobe_data import COLLARS, HATS

ROOT = CACHE / "breeds"
CHUNK = 1536
SEED = 91000000
BREEDS = (
    ("pure snow white short-haired kitten with bright blue eyes",
     "white kitten with light grey patches on its forehead and ears and vivid green eyes",
     "very fluffy long-haired white Persian kitten with a big fur ruff and orange copper eyes",
     "creamy white Siamese kitten with a dark brown face mask, dark brown ears and blue eyes"),
    ("solid jet black short-haired kitten with bright yellow eyes",
     "black and white tuxedo kitten with a white muzzle, white chest and green eyes",
     "very fluffy long-haired black kitten with a big fur ruff and orange copper eyes",
     "charcoal black kitten with faint dark stripes and bright blue eyes"),
    ("vivid orange ginger tabby kitten with dark orange stripes and green eyes",
     "orange and white bicolor kitten with a white muzzle, white blaze, white chest and amber eyes",
     "very fluffy long-haired deep red ginger kitten with a big fur ruff and golden eyes",
     "pale apricot cream ginger kitten with soft plain fur and blue eyes"),
    ("silver grey tabby kitten with bold black stripes and green eyes",
     "solid blue-grey British Shorthair kitten with round chubby cheeks and orange copper eyes",
     "grey and white bicolor kitten with a white muzzle, white blaze, white chest and blue eyes",
     "very fluffy long-haired smoky silver kitten with a big fur ruff and yellow eyes"),
)
LOOKS = (
    "Polished cartoon illustration, rounded forms, soft fluffy fur, large glossy eyes.",
    "High quality close-up photograph, realistic soft fur, crisp clear eyes.",
)
LIGHT = ("Soft even daylight.", "Warm golden light.", "Bright studio light.")


def describe(row):
    c, h, b, v, n, s, k, light = row
    # The world and view sentences are the ones used by the earlier corpora.
    return (f"{LOOKS[s]} A single adorable baby {BREEDS[c][k]}, {HATS[h]}, {WORLD[b]}. "
            f"{COLLARS[n]} {VIEWS[v]} {LIGHT[light]} Close-up bust portrait, the big head fills the "
            "frame, ears and neck visible.")


def schedule(count):
    """Balanced marginals. Headwear and setting pairs held out before stay out."""
    rng = np.random.default_rng(5519)
    rows = []
    while len(rows) < count:
        block = np.stack([rng.permutation(np.arange(192) % n) for n in (4, 12, 8, 4, 8, 2, 4, 3)], 1)
        rows += [r for r in block.tolist() if r[2] != (3*r[1] + 2) % 8]
    return rows[:count]


def draw(rows, start, folder):
    prompts = [describe(r) for r in rows]
    with tempfile.TemporaryDirectory(dir=folder, prefix="qwen-") as tmp:
        emb = encode(prompts, Path(tmp)).clone()
    pipe = teacher.decoder()
    pipe.set_progress_bar_config(disable=True)
    out = []
    for i in range(0, len(rows), 8):
        ids = list(range(i, min(i + 8, len(rows))))
        out.append(render(pipe, emb, ids, [SEED + start + j for j in ids], 256))
    del pipe, emb
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(out)


def main(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        # Same scene for all sixteen cats, once per look, then mixed scenes.
        rows = [[c, 0, 1, 0, 0, s, k, 0] for s in range(2) for c in range(4) for k in range(4)]
        rows += schedule(32)
        sheet(draw(rows, 900000, ROOT), 8, ROOT / "pilot.png")
        return
    rows = schedule(args.count)
    text = json.dumps(dict(seed=SEED, rows=rows, prompts=[describe(r) for r in rows]))
    manifest = ROOT / "schedule.json"
    if manifest.exists():
        assert manifest.read_text() == text, "Schedule changed"
    manifest.write_text(text)
    for start in range(0, len(rows), CHUNK):
        path = ROOT / f"part-{start:05}.npz"
        if path.exists():
            continue
        part = rows[start:start + CHUNK]
        x = draw(part, start, ROOT)
        tmp = ROOT / f"part-{start:05}.tmp.npz"
        np.savez(tmp, x=x, y=np.asarray(part, np.int64))
        tmp.replace(path)
        sheet(x[:96], 12, ROOT / f"sample-{start:05}.png")
        print("rendered", start + len(part), "of", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--count", type=int, default=13824)
    main(ap.parse_args())
