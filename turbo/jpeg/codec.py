"""Restricted 128x128 progressive JPEG encoder.

The first scan codes one luminance DC term per 8x8 block. Its specially
chosen canonical prefix tree makes each signed difference one byte,
including its magnitude bits. The value 255 never occurs in this scan.
All remaining scans are independent of the generated luminance DC terms.
"""

import heapq
import numpy as np
from scipy.fft import dctn

# JPEG zigzag order, ITU-T T.81 Figure A.6.
zig = np.array(
    [
        x * 8 + y
        for k in range(15)
        for x in (range(8) if k % 2 else reversed(range(8)))
        for y in [k - x]
        if 0 <= y < 8
    ]
)


def tiles(x):
    s = x.shape[-1] // 8
    return x.reshape(-1, s, 8, s, 8).transpose(0, 1, 3, 2, 4).reshape(len(x), -1, 8, 8)


def dct(x):
    return dctn(tiles(x), axes=(-2, -1), norm="ortho").reshape(len(x), -1, 64)[
        :, :, zig
    ]


def histogram(values):
    nz = values[:, :, 1:] != 0
    prev = np.concatenate(
        [
            np.zeros((len(nz), nz.shape[1], 1), int),
            np.maximum.accumulate(nz * np.arange(1, 64), axis=2)[:, :, :-1],
        ],
        2,
    )
    run = np.nonzero(nz)[2] - prev[nz]
    size = np.floor(np.log2(np.abs(values[:, :, 1:][nz]))).astype("i4") + 1
    counts = np.bincount((run % 16) * 16 + size, minlength=256)
    counts[0] = np.sum(~nz[:, :, -1])
    counts[240] = (run // 16).sum()
    assert size.max() <= 10
    return counts


def codes(hist, sparse=False):
    # Keep JPEG's all-ones padding code unused.
    hist = np.asarray(hist, "f8")
    alphabet = [0, 240] + [r * 16 + k for r in range(16) for k in range(1, 11)]
    if sparse:
        # AC scans are immutable. A new encoder can omit unused symbols.
        alphabet = [i for i in alphabet if hist[i]]
    for floor in ([0, 0.00001, 0.00004, 0.0002] if sparse else [0.00003, 0.0001, 0.0005]):
        h = [(max(hist[i], floor * hist.sum()), [i]) for i in alphabet] + [(0.1, [256])]
        heapq.heapify(h)
        depth = np.zeros(257, int)
        while len(h) > 1:
            a, x = heapq.heappop(h)
            b, y = heapq.heappop(h)
            depth[x + y] += 1
            heapq.heappush(h, (a + b, x + y))
        if depth.max() <= 16:
            break
    assert depth[256] == depth.max() <= 16
    lens = depth[:256]
    keys = sorted(alphabet, key=lambda i: (lens[i], i))
    head = bytes(np.bincount(lens, minlength=17)[1:].tolist() + keys)
    d = {}
    w = last = 0
    for i in keys:
        n = lens[i]
        w <<= n - last
        assert 0 <= w < 2**n - 1
        d[i] = format(w, "0" + str(n) + "b")
        w += 1
        last = n
    return head, d


def dc(v):
    # Category k has the prefix '1'* (7-k) + '0' and k amplitude
    # bits. The all-ones JPEG fill code stays unassigned.
    k = abs(v).bit_length()
    assert k <= 7
    return 256 - (1 << (k + 1)) + (v if v >= 0 else v + (1 << k) - 1)


def dc_scan(vals):
    return bytes(dc(int(x)) for x in np.diff(vals.astype("i4"), prepend=0))


def ac_scan(blocks, book):
    bits = []
    for row in blocks:
        zeros = 0
        for i in row[1:]:
            x = int(i)
            if x == 0:
                zeros += 1
                continue
            while zeros >= 16:
                bits.append(book[240])
                zeros -= 16
            k = abs(x).bit_length()
            bits.append(book[zeros * 16 + k])
            bits.append(format(x if x > 0 else x + (1 << k) - 1, "0" + str(k) + "b"))
            zeros = 0
        if zeros:
            bits.append(book[0])
    text = "".join(bits)
    if len(text) % 8:
        text += "1" * (-len(text) % 8)
    return int(text, 2).to_bytes(len(text) // 8, "big").replace(b"\xff", b"\xff\0")


def segment(key, payload):
    return bytes([255, key]) + (len(payload) + 2).to_bytes(2, "big") + payload


def scan(i, ac):
    return segment(0xDA, bytes([1, i, 0, 1 if ac else 0, 63 if ac else 0, 0]))


def header(qy, qb, qr, book):
    chroma = 2
    q = segment(
        0xDB,
        b"".join(bytes([i]) + bytes(map(int, t)) for i, t in enumerate((qy, qb, qr))),
    )
    sof = segment(
        0xC2, bytes([8, 0, 128, 0, 128, 3, 1, 17 * chroma, 0, 2, 17, 1, 3, 17, 2])
    )
    dht = segment(
        0xC4, bytes([0] + [1] * 8 + [0] * 8 + list(reversed(range(8))) + [16]) + book[0]
    )
    jfif = segment(0xE0, b"JFIF\0" + bytes([1, 1, 0, 0, 1, 0, 1, 0, 0]))
    return b"\xff\xd8" + jfif + q + sof + dht + scan(1, False)


def suffix(channels, book):
    parts = []
    for i, x in enumerate(channels, 1):
        parts.extend([scan(i, True), ac_scan(x, book[1])])
    return b"".join(parts) + b"\xff\xd9"
