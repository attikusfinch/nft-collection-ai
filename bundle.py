from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
name = root.parent / "studio-cats-hybrid.zip"
patterns = [
    "*.md",
    "*.py",
    "*.cjs",
    "*.tolk",
    "*.json",
    "*.html",
    "*.boc",
    "*.bin",
    "*.pt",
    "*.npz",
    "*.png",
    "series/*.png",
    "series/report.json",
    "training/*.py",
    "baseline/*.json",
    "samples/*.png",
]
with ZipFile(name, "w", ZIP_DEFLATED, compresslevel=2) as z:
    for pattern in patterns:
        for f in sorted(root.glob(pattern)):
            z.write(f, Path("hybrid") / f.relative_to(root))
with ZipFile(name) as z:
    assert z.testzip() is None
    for f in [
        "play.html",
        "README.md",
        "pool.npz",
        "series/3.png",
        "training/codec.py",
        "student.bin",
        "results.json",
        "report.html",
    ]:
        assert "hybrid/" + f in z.namelist()
    print(len(z.namelist()), name.stat().st_size)
