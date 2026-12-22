"""CPU curation for fresh FLUX.2 Klein frames (TON Studio Cats).

numpy + cv2 only, no downloads, no GPU.

    analyze(rgb)    -> {"face": bool, "box": [x, y, w, h], "quality": float, "defects": [str]}
    descriptor(rgb) -> 1-D float32, unit L2 norm
    Dedup()         -> .add(rgb, key), .match(rgb) -> None | (key, similarity)

rgb is uint8 [128, 128, 3]. A [128, 128] grayscale array is accepted too.

analyze() is thread safe: the cat-face cascades live in thread-local storage.
A missing face is never a defect (profiles, backs, tiny cats on the moon are
fine); the caller decides what to do with face=False. Dark coats and night
scenes are not penalised as exposure defects, only images that are almost
entirely black or white are.
"""

from __future__ import annotations

import os
import threading

import cv2
import numpy as np

SIZE = 128

# Gross defects analyze() may report.
DEFECTS = ("black", "white", "blank", "blurry", "border")
# A diptych/collage seam detector was tried and dropped: on this corpus it could
# not be told apart from bookshelves and doorframes. Leave collages to CLIP.

# Verified similarity at or above which Dedup.match reports a duplicate.
# Calibrated on pool.npz (see test_curate.py): synthetic copies (mirror, shifts
# up to 8 px, brightness/contrast/gamma, jpeg, noise, blur) score >= ~0.93,
# the closest frames from other themes stay <= ~0.85.
DUP_THRESHOLD = 0.89

_local = threading.local()


# --------------------------------------------------------------------------- helpers


def _check(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        raise TypeError(f"expected uint8, got {a.dtype}")
    if a.shape == (SIZE, SIZE):
        return a
    if a.shape != (SIZE, SIZE, 3):
        raise ValueError(f"expected [{SIZE},{SIZE},3], got {list(a.shape)}")
    return a


def _gray(a: np.ndarray) -> np.ndarray:
    if a.ndim == 2:
        return a
    return cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY)


def _cascades():
    c = getattr(_local, "cascades", None)
    if c is None:
        root = cv2.data.haarcascades
        c = []
        for name in ("haarcascade_frontalcatface_extended.xml", "haarcascade_frontalcatface.xml"):
            clf = cv2.CascadeClassifier(os.path.join(root, name))
            if clf.empty():
                raise RuntimeError(f"cannot load {name} from {root}")
            c.append(clf)
        _local.cascades = c
        _local.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return c, _local.clahe


def _ramp(v: float, lo: float, hi: float) -> float:
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


# --------------------------------------------------------------------------- face


def _face(g: np.ndarray):
    """Largest cat face in a 128x128 gray image, box in 128-px coordinates."""
    cascades, clahe = _cascades()
    up = cv2.resize(g, (2 * SIZE, 2 * SIZE), interpolation=cv2.INTER_LINEAR)
    best = None
    # Plain equalisation first, CLAHE second: CLAHE recovers dark coats.
    for img in (cv2.equalizeHist(up), clahe.apply(up)):
        for clf in cascades:
            found = clf.detectMultiScale(img, scaleFactor=1.08, minNeighbors=3, minSize=(40, 40))
            for x, y, w, h in found:
                if best is None or w * h > best[2] * best[3]:
                    best = (x, y, w, h)
        if best is not None:
            break
    if best is None:
        return False, [0, 0, 0, 0]
    x, y, w, h = (int(round(v / 2)) for v in best)
    w, h = min(w, SIZE - x), min(h, SIZE - y)
    return True, [x, y, w, h]


# --------------------------------------------------------------------------- defects


def _band(g: np.ndarray, side: str) -> bool:
    """A flat strip >= 3 px along this edge ending in a straight line (frame, letterbox).

    A dark background that fades into the subject is not a band: the strip must
    end in a sharp step along most of the edge.
    """
    f = g.astype(np.float32)
    strips = {"top": f, "bottom": f[::-1], "left": f.T, "right": f.T[::-1]}[side]
    rows_std = strips.std(axis=1)
    rows_mean = strips.mean(axis=1)
    w = 0
    while w < 24 and rows_std[w] < 6.0 and abs(rows_mean[w] - rows_mean[0]) < 8.0:
        w += 1
    if w < 3:
        return False
    edge = strips[w - 1]
    step = np.abs(strips[w : w + 3] - edge).max(axis=0)
    return float((step > 20.0).mean()) > 0.6


# --------------------------------------------------------------------------- analyze


def analyze(rgb: np.ndarray) -> dict:
    a = _check(rgb)
    g = _gray(a)
    f = g.astype(np.float32)

    p1, p50, p99 = np.percentile(f, (1, 50, 99))
    std = float(f.std())
    lap = float(cv2.Laplacian(g, cv2.CV_32F, ksize=3).var())
    # Sharpness of the best-focused region (subject), not the whole frame:
    # bokeh backgrounds are fine.
    cells = cv2.Laplacian(g, cv2.CV_32F, ksize=3) ** 2
    cell = cv2.resize(cells, (4, 4), interpolation=cv2.INTER_AREA)
    peak = float(np.sort(cell.ravel())[-3:].mean())
    white = float((g >= 250).mean())
    black = float((g <= 5).mean())

    defects = []
    if p99 < 28.0:
        defects.append("black")  # night scenes keep highlights (moon, eyes, planet)
    elif p1 > 235.0 or (white > 0.6 and p50 >= 248.0):
        defects.append("white")
    elif std < 5.0 or p99 - p1 < 16.0:
        defects.append("blank")
    if not defects and peak < 1500.0 and lap < 500.0:
        defects.append("blurry")
    sides = [_band(g, s) for s in ("top", "bottom", "left", "right")]
    if (sides[0] and sides[1]) or (sides[2] and sides[3]) or sum(sides) >= 3:
        defects.append("border")

    # Quality 0..1: focus (subject), contrast, tonal range, little clipping.
    # Ramps span roughly the 1st..90th percentile of the curated pool.npz.
    q_focus = _ramp(np.log(peak + 1.0), np.log(4000.0), np.log(90000.0))
    q_global = _ramp(np.log(lap + 1.0), np.log(1500.0), np.log(40000.0))
    q_contrast = _ramp(std, 25.0, 85.0)
    q_range = _ramp(p99 - p1, 120.0, 250.0)
    clip = max(0.0, white - 0.15) + max(0.0, black - 0.35)  # dark scenes tolerated
    q_clip = 1.0 - _ramp(clip, 0.0, 0.4)
    quality = (0.40 * q_focus + 0.15 * q_global + 0.20 * q_contrast + 0.15 * q_range + 0.10 * q_clip)
    if defects:
        quality *= 0.5
    face, box = _face(g)
    return {
        "face": bool(face),
        "box": [int(v) for v in box],
        "quality": round(float(np.clip(quality, 0.0, 1.0)), 4),
        "defects": defects,
    }


# --------------------------------------------------------------------------- descriptor

_W_LUM, _W_HOG, _W_COL = 1.0, 1.0, 0.5


def descriptor(rgb: np.ndarray) -> np.ndarray:
    """Unit-norm float32 vector; cosine similarity = dot product.

    16x16 blurred luminance (zero mean, unit variance: brightness/contrast
    invariant) + 4x4x8 gradient-orientation histogram (Hellinger) + 4x4 Lab
    chroma. Blur before pooling gives tolerance to shifts of a few pixels.
    Mirror invariance is handled by Dedup, which also queries the flip.
    """
    a = _check(rgb)
    g = _gray(a).astype(np.float32)

    small = cv2.resize(cv2.GaussianBlur(g, (0, 0), 2.0), (16, 16), interpolation=cv2.INTER_AREA)
    lum = small.ravel() - small.mean()
    lum /= np.linalg.norm(lum) + 1e-6

    m = cv2.resize(cv2.GaussianBlur(g, (0, 0), 1.0), (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi) * (8 / np.pi)  # unsigned, 8 bins
    b0 = np.floor(ang).astype(np.int32) % 8
    t = ang - np.floor(ang)
    w0, w1 = mag * (1 - t), mag * t
    b1 = (b0 + 1) % 8
    hist = np.stack([np.where(b0 == k, w0, 0) + np.where(b1 == k, w1, 0) for k in range(8)])
    hog = hist.reshape(8, 4, 16, 4, 16).sum(axis=(2, 4)).ravel()
    hog = np.sqrt(hog / (hog.sum() + 1e-6))
    hog -= hog.mean()
    hog /= np.linalg.norm(hog) + 1e-6

    if a.ndim == 3:
        lab = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2LAB).astype(np.float32)
        ab = cv2.resize(lab[..., 1:], (4, 4), interpolation=cv2.INTER_AREA) - 128.0
        col = (ab / 64.0).ravel()
    else:
        col = np.zeros(32, np.float32)

    v = np.concatenate([_W_LUM * lum, _W_HOG * hog, _W_COL * col]).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-6
    return v


DIM = 256 + 128 + 32


# --------------------------------------------------------------------------- dedup


def _edges(g: np.ndarray) -> np.ndarray:
    """64x64 gradient-magnitude map, uint8 scaled to its own max (NCC ignores scale)."""
    t = cv2.GaussianBlur(cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), _VERIFY_SIGMA)
    gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
    m = np.sqrt(gx * gx + gy * gy)
    return np.rint(m * (255.0 / (float(m.max()) + 1e-6))).astype(np.uint8)


_VERIFY_SIGMA = 2.0
_PAD = 4  # +-4 px at 64x64 = +-8 px at 128x128


def _verify(q_edges: np.ndarray, c_edges: np.ndarray) -> float:
    """Best normalized cross-correlation over shifts up to +-8 px, plain or mirrored."""
    tpl = q_edges[_PAD:-_PAD, _PAD:-_PAD].astype(np.float32)
    c = c_edges.astype(np.float32)
    best = -1.0
    for img in (c, np.ascontiguousarray(c[:, ::-1])):
        r = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
        best = max(best, float(np.nan_to_num(r, nan=-1.0).max()))
    return best


class Dedup:
    """Near-duplicate index, two stages.

    1. Shortlist: cosine of descriptor() for the frame and its mirror against a
       contiguous float32 matrix (one small GEMM), top `shortlist` above `floor`.
    2. Verify: normalized cross-correlation of 64x64 gradient-magnitude maps,
       searched over shifts up to +-8 px and over the mirror. This score is the
       similarity returned by match() and compared with `threshold`.

    Invariant to mirroring, shifts up to ~8 px, brightness/contrast/gamma,
    jpeg, mild noise and blur. Zoom > ~3% and rotation > ~2 degrees are not
    duplicates by design. Memory ~5.7 KB per entry (15k -> ~85 MB).
    add/match/best are guarded by a lock; heavy work happens outside it.
    """

    def __init__(self, threshold: float = DUP_THRESHOLD, shortlist: int = 8, floor: float = 0.5):
        self.threshold = float(threshold)
        self.shortlist = int(shortlist)
        self.floor = float(floor)
        self._m = np.zeros((256, DIM), np.float32)
        self._e = np.zeros((256, 64, 64), np.uint8)
        self._keys: list = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._keys)

    def add(self, rgb: np.ndarray, key) -> None:
        a = _check(rgb)
        v, e = descriptor(a), _edges(_gray(a))
        with self._lock:
            n = len(self._keys)
            if n == len(self._m):
                self._m = np.concatenate([self._m, np.zeros_like(self._m)])
                self._e = np.concatenate([self._e, np.zeros_like(self._e)])
            self._m[n] = v
            self._e[n] = e
            self._keys.append(key)

    def best(self, rgb: np.ndarray):
        """(key, similarity) of the best verified candidate regardless of threshold, or None."""
        a = _check(rgb)
        q = np.stack([descriptor(a), descriptor(np.ascontiguousarray(a[:, ::-1]))])
        qe = _edges(_gray(a))
        with self._lock:
            n = len(self._keys)
            if n == 0:
                return None
            s = (self._m[:n] @ q.T).max(axis=1)
            k = min(self.shortlist, n)
            idx = np.argpartition(-s, k - 1)[:k] if k < n else np.arange(n)
            idx = [int(i) for i in idx if s[i] >= self.floor]
            cands = [(self._keys[i], self._e[i].copy()) for i in idx]
        best = None
        for key, ce in cands:
            v = _verify(qe, ce)
            if best is None or v > best[1]:
                best = (key, v)
        return best

    def match(self, rgb: np.ndarray):
        """None, or (key, similarity) of the best entry with similarity >= threshold."""
        r = self.best(rgb)
        if r is None or r[1] < self.threshold:
            return None
        return r
