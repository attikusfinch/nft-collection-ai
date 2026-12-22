"""Diagnostic panels of unmodified teacher outputs in schedule order."""

import json
from config import OUTPUT, THEMES
from generate import path, sample
from PIL import Image
import numpy as np


def panel(rows, file, cols):
    board = Image.new("RGB", (128 * cols, 128 * ((len(rows) + cols - 1) // cols)))
    for i, s in enumerate(rows):
        if s and path(s).is_file():
            pic = Image.frombytes("RGB", (128, 128), path(s).read_bytes())
            board.paste(pic, (i % cols * 128, i // cols * 128))
    board.save(file)


def inspect(rows):
    print("scene n face size>=32 sceneOK coatOK catMedian qualityMedian")
    for scene in [t // 3 for t in THEMES[::3]] + [None]:
        group = [s for s in rows if scene is None or s["theme"] // 3 == scene]
        if group:
            print(
                scene,
                len(group),
                sum(s["face"] for s in group),
                sum(s["box"][2] >= 32 for s in group),
                sum(s["rank"] == 1 for s in group),
                sum(s["coat"] >= 0 for s in group),
                round(float(np.median([s["cat"] for s in group])), 3),
                round(float(np.median([s["quality"] for s in group])), 2),
            )


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("--score", action="store_true")
    args = a.parse_args()
    items = [
        sample(t, r) for r in range(5) for t in THEMES if path(sample(t, r)).is_file()
    ]
    if items:
        panel(items[:60], OUTPUT / "preview.png", 9)
    if args.score:
        from score import Judge

        rows = list(Judge("cuda").score(items))
        (OUTPUT / "pilot.json").write_text(json.dumps(rows))
        inspect(rows)
