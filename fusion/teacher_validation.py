"""Build the external calibration split in a separate directory.

Only the evaluation script reads this file. All (accessory, setting) pairs
here are absent for every coat and view from the training corpus.
"""
import argparse
from pathlib import Path
import tempfile
import gc
from itertools import product

from vocabulary import CACHE, combinations, prompt, holdout
from teacher_data import encode, render, sheet, teacher, np


def main(extra=False, native=False):
    assert not native or extra
    root = CACHE / ("test-native256" if native else "test-extra" if extra else "test-256")
    root.mkdir(exist_ok=True, parents=True)
    dest = root / "heldout.npz"
    if dest.exists():
        print("Already generated", dest)
        return
    rows = combinations(True)
    assert len(rows) == 32 and all(holdout(g, w) for c, g, w in rows)
    if extra:
        from extra_data import describe
        labels = [(*x,v,n,s) for v,n,s,x in product(range(4), range(4), range(3), rows)]
        texts = [describe((c,g,w),s,n,v) for c,g,w,v,n,s in labels]
        first = 92800000
        with tempfile.TemporaryDirectory(dir=root, prefix="qwen-") as folder:
            assert Path(folder).resolve().parent == root.resolve()
            emb = encode(texts, Path(folder))
            gc.collect()
    else:
        texts = [prompt(x, view=v) for v in range(4) for x in rows]
        first = 91900000
        labels = rows*12
        emb = encode(texts, root)
    pipe = teacher.decoder()
    pipe.set_progress_bar_config(disable=True)
    out = []
    for j in range(0, len(labels), 8):
        ids = list(range(j, j+8))
        out.append(render(pipe, emb, [v % len(texts) for v in ids],
                          [first+v for v in ids], 256, output_size=256 if native else 128))
        if (j+8) % 64 == 0:
            print(j+8, "calibration examples", flush=True)
    x = np.concatenate(out)
    tmp = root / "test.part.npz"
    np.savez(tmp, x=x, labels=np.array(labels, dtype="i4"),
             seeds=np.arange(len(x))+first)
    tmp.replace(dest)
    sheet(x[:32], 8, root / "reference-only.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--native", action="store_true")
    main(**vars(ap.parse_args()))
