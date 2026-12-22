"""Admission policy, global duplicate checks and TON-compatible luminance export."""

import json
from collections import Counter
import numpy as np
from config import ROOT, THEMES
from curate import Dedup
from score import read


def luma(rgb):
    return np.rint((rgb * np.array([0.299, 0.587, 0.114])).sum(-1)).astype("u1")


def reject(s):
    if s["defects"]:
        return s["defects"][0]
    if s["quality"] < 0.45:
        return "quality"
    if s["cat"] < -0.008:
        return "subject"
    if s["coat"] < -0.005:
        return "coat"
    if s["rank"] != 1 or s["scene"] < 0:
        return "scene"
    if not s["face"]:
        return "no_face"
    if s["box"][2] < 30:
        return "small_face"
    lo, hi = s["light"]
    if hi < 65 or (lo < 5 and hi < 90) or hi - lo < 32:
        return "face_exposure"
    return None


def atomic(file, content):
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(file)


class Selection:
    def __init__(self, target, old=ROOT.parent / "pool.npz"):
        self.target = target
        self.index = Dedup()
        self.accepted = []
        self.hist = Counter()
        self.reasons = Counter()
        self.tries = Counter()
        self.pixels = []
        if old is not None:
            with np.load(old) as f:
                for a, n in zip(f["x"], f["names"], strict=True):
                    self.index.add(a, str(n))

    def accept(self, s, y):
        self.index.add(y, s["seed"])
        self.accepted.append(s)
        self.pixels.append(y)
        self.hist[s["theme"]] += 1

    def record(self, s, replay=False):
        t = s["theme"]
        if replay:
            reason = s["reject"]
            if not reason:
                self.accept(s, luma(read(s)))
        else:
            reason = "quota" if self.hist[t] >= self.target else reject(s)
            if not reason:
                y = luma(read(s))
                near = self.index.match(y)
                if near is not None:
                    reason = "duplicate"
                    s["nearest"], s["similarity"] = near
                else:
                    self.accept(s, y)
            s["reject"] = reason
        if reason:
            self.reasons[reason] += 1
        self.tries[t] += 1

    def summary(self):
        return dict(
            generated=self.tries.total(),
            accepted=len(self.accepted),
            goal=self.target * len(THEMES),
            with_face=sum(s["face"] for s in self.accepted),
            exact_scene=sum(s["rank"] == 1 for s in self.accepted),
            exact_coat=sum(s["coat"] >= 0 for s in self.accepted),
            rejected=dict(self.reasons),
            per_theme={
                t: dict(attempts=self.tries[t], accepted=self.hist[t]) for t in THEMES
            },
        )

    def export(self, folder):
        if not self.accepted:
            return
        ids = np.array([s["theme"] for s in self.accepted], dtype=np.int32)
        seeds = np.array([s["seed"] for s in self.accepted])
        names = np.array([f"klein-{s['theme']}-{s['seed']}.rgb" for s in self.accepted])
        held = np.zeros(len(ids), bool)
        for t in THEMES:
            ix = np.flatnonzero(ids == t)
            # Draw only after deduplication. Never repeat a frame to fill a quota.
            ix = np.random.default_rng(8300 + t).permutation(ix)
            held[ix[: len(ix) // 10]] = True
        p = folder / "pool.npz"
        tmp = p.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f, x=np.stack(self.pixels), ids=ids, names=names, held=held, seeds=seeds
            )
        tmp.replace(p)