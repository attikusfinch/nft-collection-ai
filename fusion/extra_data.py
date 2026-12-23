"""Extra independent text attributes, keeping the same held-out pairs.

Uses local weights only. A preset includes a visual style and a second
wearable, independent of headgear. There are no preset-specific poses.
"""
import argparse
import gc
import json
import time
import tempfile

import numpy as np

from vocabulary import STYLES, VIEWS, COATS, GEAR, WORLD, CACHE, combinations, prompt
from teacher_data import encode, render, sheet, teacher, torch

NECK = (
    "",
    "A thick knitted bright red winter scarf is wrapped around its neck.",
    "There is a large vivid blue bow tie under the kitten's chin.",
    "It wears a green collar with a large round golden bell under its chin.",
)


def describe(pair, style, neck, view):
    if not neck:
        return prompt(pair, style, view)
    c, h, b = pair
    return (
        f"{STYLES[style]} A single adorable baby {COATS[c]} kitten {GEAR[h]}, "
        f"{WORLD[b]}. {NECK[neck]} {VIEWS[view]} Centered chest-up portrait, "
        "the whole head, ears and neck visible. Both eyes open. Full background. No text."
    )


def produce(args):
    root = CACHE/"extras"
    seen = combinations()
    n = len(seen)
    if args.pilot:
        base = [(i*29+11) % n for i in range(16)]
        tasks = [(s, j) for s in range(3) for j in range(1, 4)]
        paths = [root/"pilot"]
        texts = [[describe(seen[k], s, j, i % 4) for s, j in tasks for i, k in enumerate(base)]]
    else:
        tasks = [(s, j) for s in args.styles for j in args.neck if s or j]
        paths = [root/f"style-{s}-neck-{j}" for s, j in tasks]
        texts = [[describe(pair, s, j, v) for v in range(4) for pair in seen] for s, j in tasks]
    start = time.monotonic()
    total = 0
    for i, (folder, prompts) in enumerate(zip(paths, texts)):
        if args.pilot:
            pending = [0]
        else:
            pending = [r for r in range(args.rounds) if not (folder/f"round-{r:03}.npz").exists()]
        if not pending:
            continue
        folder.mkdir(exist_ok=True, parents=True)
        manifest = folder/"texts.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == prompts
        else:
            manifest.write_text(json.dumps(prompts, indent=2))
        print("encoding", folder.name, flush=True)
        cache = folder/"emb/texts.json"
        if cache.exists():
            emb = encode(prompts, folder)
        else:
            # One private temporary directory bounds disk use, including
            # when the encoder and transformer don't fit on the GPU at once.
            with tempfile.TemporaryDirectory(dir=folder, prefix="qwen-") as tmp:
                from pathlib import Path
                assert Path(tmp).resolve().parent == folder.resolve()
                emb = encode(prompts, Path(tmp))
                gc.collect()
        pipe = teacher.decoder()
        pipe.set_progress_bar_config(disable=True)
        for r in pending:
            if args.pilot:
                indices = np.arange(len(prompts))
                seeds = 7613000 + indices % 16
            else:
                style, neck = tasks[i]
                seq = 4*style + neck
                rng = np.random.default_rng(13415 + 250*seq + r)
                ids = rng.permutation(n)
                labels = np.asarray(seen, dtype=np.int32)[ids]
                views = (r + ids*3 + seq) % 4
                indices = ids + n*views
                seeds = 73000000 + seq*100000 + r*1024 + ids
            chunks = []
            for j in range(0, len(indices), args.batch):
                sl = slice(j, j + args.batch)
                chunks.append(render(pipe, emb, indices[sl].tolist(), seeds[sl], 256))
            images = np.concatenate(chunks)
            total += len(images)
            elapsed = time.monotonic()-start
            print(folder.name, "round", r+1, "images", total, "seconds", round(elapsed),
                  "per image", round(elapsed/total, 4), flush=True)
            if args.pilot:
                sheet(images[::2], 8, folder/"examples.png")
                sheet(images, 16, folder/"all.png")
            else:
                tmp = folder/f"round-{r:03}.part.npz"
                np.savez(tmp, x=images, labels=labels, seeds=seeds, views=views)
                tmp.replace(folder/f"round-{r:03}.npz")
                if r == 0:
                    sheet(images[:32], 8, folder/"examples.png")
        del pipe, emb
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--styles", nargs="+", type=int, choices=(0,1,2), default=[0,1,2])
    ap.add_argument("--neck", nargs="+", type=int, choices=range(4), default=[0,1,2,3])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--batch", type=int, choices=(4,8,16), default=8)
    args = ap.parse_args()
    assert 0 < args.rounds <= 64
    produce(args)
