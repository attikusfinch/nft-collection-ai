"""Local FLUX.2-klein-4B data generation. The teacher is never in the mint path."""

import argparse
import gc
import json
import sys
import time
from vocabulary import CACHE, HERE, combinations, prompt, holdout

# Keep every artifact, including Qwen embeddings, isolated from the
# previous corpus. Reuse the project's offline teacher loader.
sys.path.insert(0, str(HERE.parent / "corpus"))
import teacher
import torch
import numpy as np
from PIL import Image


def encode(prompts, folder):
    path = folder / "emb"
    path.mkdir(exist_ok=True, parents=True)
    index = path / "texts.json"
    if index.exists():
        assert json.loads(index.read_text()) == prompts
    else:
        teacher.OUTPUT = folder
        with torch.inference_mode():
            teacher.encode(prompts)
        index.write_text(json.dumps(prompts, indent=2))
        gc.collect()
        torch.cuda.empty_cache()
    return torch.cat(
        [
            torch.load(path / f"{i}.pt", mmap=True, weights_only=True)
            for i in range(0, len(prompts), 6)
        ]
    )


@torch.inference_mode()
def render(pipe, emb, indices, seeds, side, output_size=128):
    gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]
    im = pipe(
        prompt_embeds=emb[indices].to("cuda"),
        width=side,
        height=side,
        num_inference_steps=4,
        guidance_scale=1.0,
        generator=gens,
        output_type="pt",
    ).images
    assert torch.isfinite(im).all()
    assert 0 < output_size <= side and im.shape[2:] == (side, side)
    out = im.float()
    if output_size != side:
        out = torch.nn.functional.interpolate(
            out, size=output_size, mode="bicubic", antialias=True
        )
    return out.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def sheet(x, cols, dest):
    side = x[0].shape[0]
    row = np.stack(x).reshape(-1, cols, side, side, 3).transpose(0, 2, 1, 3, 4)
    Image.fromarray(row.reshape(-1, side * cols, 3)).save(dest)


def pilot(args):
    root = CACHE / f"pilot{args.side}"
    pairs = []
    for j in range(16):
        h = j % 8
        bg = (5 * h + 1 + 2 * (j // 8)) % 8
        assert not holdout(h, bg)
        pairs.append(((h + j // 8) % 4, h, bg))
    print("training examples", pairs, flush=True)
    prompts = [prompt(p, k, j // 4 % 4) for k in range(4) for j, p in enumerate(pairs)]
    emb = encode(prompts, root)
    pipe = teacher.decoder()
    pipe.set_progress_bar_config(disable=True)
    images = []
    start = time.monotonic()
    for i in range(0, len(prompts), args.batch):
        idx = list(range(i, min(i + args.batch, len(prompts))))
        images.extend(
            render(pipe, emb, idx, [5610000 + (j % 16) for j in idx], args.side)
        )
        print("drawn", len(images), round(time.monotonic() - start, 2), "s", flush=True)
    sheet(images, 8, root / "pilot.png")


def draw_dataset(args):
    """Persist complete rounds, with disjoint seeds and no conditioning leaks."""
    base = CACHE / "kitten-256"
    base.mkdir(exist_ok=True, parents=True)
    if args.side != 256 or args.batch not in (4, 8, 16):
        raise ValueError("Use 256 pixel teacher samples in batches of 4, 8 or 16")
    # Restrict the teacher to the training pairs. No embeddings for a
    # withheld accessory/setting combination enter the generation cache.
    training = combinations()
    assert len(training) == 224 and len(combinations(True)) == 32
    assert all(not holdout(g, b) for c, g, b in training)
    prompts = [prompt(pair, 0, v) for v in range(4) for pair in training]
    spec = {
        "style": 0,
        "size": args.side,
        "steps": 4,
        "batch": args.batch,
        "seed": 68000000,
        "train": training,
        "prompts": prompts,
    }
    desc = base / "schedule.json"
    txt = json.dumps(spec, indent=2)
    if desc.exists() and desc.read_text() != txt:
        raise ValueError("Training data schedule has changed")
    desc.write_text(txt)
    pending = [
        i for i in range(args.rounds) if not (base / f"round-{i:03}.npz").exists()
    ]
    if not pending:
        return
    emb = encode(prompts, base)
    pipe = teacher.decoder()
    pipe.set_progress_bar_config(disable=True)
    start = time.monotonic()
    total = 0
    n = len(training)
    for r in pending:
        rng = np.random.default_rng(9000 + r)
        ids = rng.permutation(n)
        labels = np.array(training, "i4")[ids]
        views = (r + ids * 3) % 4
        indices = ids + n * views
        seeds = spec["seed"] + 1024 * r + ids
        chunks = []
        for j in range(0, n, args.batch):
            sl = slice(j, j + args.batch)
            chunk = render(pipe, emb, indices[sl].tolist(), seeds[sl], args.side)
            chunks.append(chunk)
        images = np.concatenate(chunks)
        assert images.shape == (n, 128, 128, 3)
        tmp = base / f"round-{r:03}.part.npz"
        np.savez(tmp, x=images, labels=labels, seeds=seeds, views=views)
        tmp.replace(base / f"round-{r:03}.npz")
        total += n
        dt = time.monotonic() - start
        print(
            "round",
            r + 1,
            "of",
            args.rounds,
            "drawn",
            total,
            "seconds",
            round(dt),
            "per image",
            round(dt / total, 4),
            flush=True,
        )
        if r % 8 == 0:
            sheet(images[:48], 8, base / f"sample-{r:03}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=0)
    args = parser.parse_args()
    if args.rounds > 0:
        draw_dataset(args)
    else:
        pilot(args)
