"""More teacher drawings. Same prompts as fusion/breeds_data.py, new rows and seeds.

Every hat meets every background here, and glasses in profile are drawn often.
Existing files are never touched.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
from breeds_data import describe
from teacher_data import encode, render, sheet, teacher
import gc, tempfile, torch

ROOT, SEED = HERE/"tmp/more", 97000000


def schedule(count):
    rng = np.random.default_rng(90210)
    rows = []
    while len(rows) < count:
        b = np.stack([rng.permutation(np.arange(192) % n) for n in (4, 12, 8, 4, 8, 2, 4, 3)], 1)
        extra = np.stack([rng.permutation(np.arange(16) % n) for n in (4, 12, 8, 4, 8, 2, 4, 3)], 1)
        extra[:, 1], extra[:, 3] = 2, 1   # glasses, side view
        rows += b.tolist() + extra.tolist()
    return rows[:count]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--count", type=int, default=24576)
    ap.add_argument("--chunk", type=int, default=1536); ap.add_argument("--batch", type=int, default=8); a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = schedule(a.count)
    for start in range(0, len(rows), a.chunk):
        path = ROOT/f"part-{start:05}.npz"
        if path.exists(): continue
        part = rows[start:start+a.chunk]
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="qwen-") as tmp:
            emb = encode([describe(r) for r in part], Path(tmp)).clone()
        pipe = teacher.decoder(); pipe.set_progress_bar_config(disable=True)
        x = np.concatenate([render(pipe, emb, list(range(i, min(i+a.batch, len(part)))), [SEED+start+j for j in range(i, min(i+a.batch, len(part)))], 256) for i in range(0, len(part), a.batch)])
        del pipe, emb; gc.collect(); torch.cuda.empty_cache()
        np.savez(ROOT/"part.tmp.npz", x=x, y=np.asarray(part, np.int64)); (ROOT/"part.tmp.npz").replace(path)
        sheet(x[:96], 12, ROOT/f"sample-{start:05}.png")
        print("rendered", start+len(part), "of", len(rows), flush=True)
