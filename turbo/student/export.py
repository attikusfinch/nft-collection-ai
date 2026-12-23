"""Export the learned noise basis and 32-tile integer transform."""
import argparse
from pathlib import Path

import numpy as np
from samples import CACHE

HERE = Path(__file__).resolve().parent


def encode(out, file):
    fit = np.load(file)
    w = fit["weights"]
    assert w.shape == (16, 7, 1024)
    assert w.dtype == np.int8
    assert abs(w.astype(np.int16)).sum(1).max() <= 380
    assert w[:, :6].min() >= -64 and w[:, :6].max() <= 63
    assert w[:, 6].min() >= -8 and w[:, 6].max() <= 7
    c = fit["codes"].astype(np.int32)
    assert c.shape == (960, 1024, 11)
    widths = np.array([8, 5, 5, 3, 3, 4, 4, 5, 3, 2, 4])
    c += np.array([0, 16, 16, 4, 4, 8, 8, 16, 4, 2, 0])
    assert np.all(c >= 0) and np.all(c < (1 << widths))
    dc, x, y, rx, ry, xx, yy, e, u, j, g = c.transpose(2, 0, 1)
    dc = (dc + 129 - 8*g) | (g << 9) | (j << 13)
    planes = (dc & 255, dc >> 8, x | rx << 5, y | ry << 5, xx | yy << 4, e | u << 5)
    # The compiler reorders tiles to avoid transposing individual pixels.
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("wb") as f:
        w.tofile(f)
        np.stack(planes, 2).astype("u1").tofile(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=Path, default=CACHE / "refined.npz")
    p.add_argument("--out", type=Path, default=HERE / "student.bin")
    args = p.parse_args()
    encode(args.out, args.fit)
