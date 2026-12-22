"""Generate a portable HTML contact sheet from completed round files."""

import base64
import io
from pathlib import Path
import json
from PIL import Image
from config import OUTPUT, THEMES
from generate import path

TITLES = [
    "На одеяле",
    "На ступеньке",
    "На прогулке",
    "На Луне",
    "За едой",
    "Пираты",
    "Кондитеры",
    "Диджеи",
    "В библиотеке",
    "В корзине",
    "В снегу",
    "С короной",
    "Волшебники",
    "Космонавты",
    "Подсолнухи",
    "Ковбои",
    "С тыквой",
    "В очках",
    "В розах",
    "В коробке",
]


def picture(row):
    file = io.BytesIO()
    Image.frombytes("RGB", (128, 128), path(row).read_bytes()).save(file, format="PNG")
    return base64.b64encode(file.getvalue()).decode("ascii")


def build(strict=False):
    rows = [
        s
        for f in sorted((OUTPUT / "rounds").glob("*.json"))
        for s in json.loads(f.read_text())
    ]
    passed = [s for s in rows if not s["reject"]]
    if strict:
        import numpy as np

        with np.load(OUTPUT / "train.npz") as a, np.load(OUTPUT / "held.npz") as b:
            train = set(a["seeds"])
            held = set(b["seeds"])
        passed = [s for s in passed if s["seed"] in train or s["seed"] in held]
        if len(passed) != len(train) + len(held):
            raise ValueError("Split does not match the campaign")
    sections = []
    for name, t in zip(TITLES, THEMES[::3], strict=True):
        section = {
            "title": name,
            "n": sum(s["theme"] // 3 == t // 3 for s in passed),
            "total": sum(s["theme"] // 3 == t // 3 for s in rows),
            "samples": [],
        }
        if strict:
            section["train"] = sum(
                s["theme"] // 3 == t // 3 and s["seed"] in train for s in passed
            )
        for k in range(t, t + 3):
            matches = [s for s in passed if s["theme"] == k]
            if strict and len(matches) >= 3:
                matches = [matches[0], matches[len(matches) // 2], matches[-1]]
            section["samples"].append([[s["seed"], picture(s)] for s in matches[:3]])
        sections.append(section)
    source = (Path(__file__).with_name("gallery.html")).read_text(encoding="utf-8")
    dest = OUTPUT / ("selected.html" if strict else "gallery.html")
    dest.write_text(
        source.replace("/*DATA*/[]", json.dumps(sections, ensure_ascii=False)).replace(
            "ALL_COUNTS", f"{len(passed)} из {len(rows)}"
        ),
        encoding="utf-8",
    )
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    build(parser.parse_args().strict)
