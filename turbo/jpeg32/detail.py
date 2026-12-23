"""Trade JPEG high-frequency precision against message size.

Each 8x8 block is optimized for the squared reconstruction error plus
a penalty for compressed bits. The high frequency stream contains no
per-seed information, so the same sparse codebook works on every mint.
"""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from projection import Q

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jpeg"))
import codec  # noqa: E402
import train as teacher  # noqa: E402

EXE = (
    HERE.parent / "tmp" / "jpeg32" / ("optimize.exe" if os.name == "nt" else "optimize")
)


def optimize(target, weights, cost, lengths):
    rows = int(target.size // 64)
    values = np.column_stack(
        (
            np.broadcast_to(cost, target.shape[:-1]).reshape(rows),
            np.broadcast_to(weights, target.shape).reshape(rows, 64),
            target.reshape(rows, 64),
        )
    )
    data = rows.to_bytes(4, "little") + lengths + values.astype("<f4").tobytes()
    result = subprocess.run([str(EXE)], input=data, check=True, stdout=subprocess.PIPE)
    return np.frombuffer(result.stdout, "<i2").astype("i4").reshape(target.shape)


def ac_book(y, uv):
    hist = codec.histogram(y) + codec.histogram(uv[:, 0]) + codec.histogram(uv[:, 1])
    return codec.codes(hist, sparse=True)


def quantize(plane, colors, quality=0.605, penalty=2.30):
    qy = np.rint(teacher.QY * quality).clip(1, 255).astype("i4")
    qy[0] = Q
    source = plane / qy
    y = np.rint(source).astype("i4")
    # AC factors for the four lights can be quantized independently of
    # the original chroma DC steps used to fit the dynamic projection.
    qc = np.rint(teacher.QC * 0.46).clip(1, 255).astype("i4")
    fits = [teacher.color_fit(x, steps=qc) for x in np.split(colors, 60)]
    uv = np.concatenate([x[0] for x in fits])
    quant = np.stack([x[1] for x in fits])
    w = np.repeat(quant, 16, axis=0)[:, :, :, None].astype("f8")
    target = (colors * w).sum(1) / np.square(w).sum(1)
    chroma_weights = np.square(w).mean(1)
    energy = np.maximum(1, np.square(plane[:, :, 1:]).sum(-1) / 64)
    cost = penalty * (1 + energy / 140) ** 0.27
    for _ in range(2):
        _, codes = ac_book(y, uv)
        lengths = bytes(len(codes.get(i, "0" * 16)) for i in range(256))
        y = optimize(source, np.square(qy), cost, lengths)
        uv = optimize(target, chroma_weights, penalty * 1.4, lengths)
    return y, uv, qy, quant, ac_book(y, uv)


def compress(plane, colors):
    EXE.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            str(HERE / "optimize.cpp"),
            "-o",
            str(EXE),
        ],
        check=True,
    )
    y, uv, qy, quant, book = quantize(plane, colors)
    import measure as reference

    heads = reference.parse()[1][3]
    quant[:, :, :, 0] = heads[:, :, [90, 155]]
    headers = [codec.header(qy, *pair, book) for o in quant for pair in o]
    ends = [codec.suffix((r, *c), book) for r, c in zip(y, uv)]
    return headers, ends
