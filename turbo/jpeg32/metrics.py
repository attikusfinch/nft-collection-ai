"""Independent file decoder and image fidelity evaluation for SC32."""

import hashlib
import json
import zlib

import numpy as np

from fit import CHANNELS, CACHE, HERE, INPUTS, codec, reference, teacher
from projection import UV, Y, bank, expand, response


def parse(path=HERE / "jpeg32.bin"):
    raw = zlib.decompress(path.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    assert raw[:4] == b"SC32"
    cursor = 4

    def take(dtype, *shape):
        nonlocal cursor
        v = np.frombuffer(raw, dtype, np.prod(shape), cursor).reshape(*shape)
        cursor += v.nbytes
        return v.astype("i4") if dtype != "u1" else v

    basis = take("<i2", 16, 5, 32, 7)
    mask = take("u1", 960, 3, 384)
    base = take("<i2", 960, 384)
    adjust = take("i1", 960, 4, 3)
    width = take("<u2", 1)[0]
    heads = take("u1", 60, 4, width)
    lengths = take("<u2", 960)
    edges = cursor + np.cumsum(np.r_[0, lengths])
    assert edges[-1] == len(raw)
    ends = [raw[i:j] for i, j in zip(edges, edges[1:])]
    return digest, (basis, mask, base, adjust, heads, ends)


def render(net, pos, seeds):
    basis, masks, base, adjust, heads, ends = net
    light = (seeds ^ (seeds >> 7) ^ (seeds >> 14)) & 3
    activations = (teacher.latent(seeds, 7) @ expand(basis[bank(pos)]).T + 32896) >> 8
    result = [heads[pos // 16, level].tobytes() for level in light]
    for i, sl in enumerate(CHANNELS):
        x = activations[:, :256] if not i else activations[:, 256:]
        values = response(x, masks[pos, :, sl], base[pos, sl], UV if i else Y)
        assert values.min() >= -128 and values.max() <= 127
        for k, (dc, level) in enumerate(zip(values, light)):
            if i:
                result[k] += codec.scan(i + 1, False)
            result[k] += codec.dc_scan(dc + adjust[pos, level, i])
    return [pic + ends[pos] for pic in result]


if __name__ == "__main__":

    def checked():
        net = parse()
        assert net[0] == json.loads(INPUTS.read_text())["jpeg32Model"]
        return net

    reference.audit(checked, render, "jpeg32", CACHE)
