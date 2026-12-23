"""Pack the learned predictor coefficients. zlib is for disk transport only."""
import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "tmp" / "delta"


def differences(q):
    d = q.copy()
    d[:, :, 1:] -= q[:, :, :-1]
    d[:, 1:] -= d[:, :-1]
    return d


def encode(path, output, verify=True):
    fit = np.load(path)
    w, g, q = fit["weights"], fit["gains"], fit["q"]
    lens = fit["lens"]
    assert w.shape == (16, 7, 256) and w.dtype == np.int8
    assert g.shape == (960, 256) and g.dtype == np.uint8 and g.max() <= 15
    assert q.shape == (960, 128, 128) and q.dtype == np.uint8
    assert lens.shape == (259,) and np.all((1 <= lens) & (lens <= 14))
    assert float(fit["scale"]) == 3.25
    # 13/4 luminance steps, signed residuals mapped to a 255-entry tuple
    # by adding 48. bounds.cpp checks this for every permitted input.
    header = b"SCD1" + bytes([13, 48]) + lens.astype("u1").tobytes()
    data = header + w.tobytes() + g.tobytes() + differences(q).tobytes()
    digest = hashlib.sha256(data).hexdigest()
    print("unpacked", len(data), digest)
    if verify:
        assert digest == json.loads((HERE.parent / "fixtures.json").read_text())["deltaModel"]
    raw = zlib.compress(data, 9)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_bytes(raw)
    print("packed", len(raw), output)
    return digest


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fit", type=Path, default=CACHE / "fit.npz")
    cli.add_argument("--out", type=Path, default=CACHE / "delta.bin")
    args = cli.parse_args()
    encode(args.fit, args.out)
