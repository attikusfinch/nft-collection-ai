"""Sandbox mint against the experimental checkpoint in a disposable directory."""

from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from bench import ROOT, switch, m


def verify():
    switch(True)
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        stage = Path(d)
        for pattern in [
            "*.tolk",
            "*.cjs",
            "book.bin",
            "cfg.boc",
            "keys.json",
            "palettes.json",
        ]:
            for p in Path(".").glob(pattern):
                shutil.copy2(p, stage / p.name)
        # The seventh 16-wide group fits the second cell already used by groups five and six.
        for file, edits in {
            "model.cjs": [("128, 96), matrix(10, 96,", "128, 112), matrix(10, 112,")],
            "infer.cjs": [
                ("Int32Array(96)", "Int32Array(112)"),
                ("128, 96)", "128, 112)"),
                ("layer(96,", "layer(112,"),
            ],
            "Generate.tolk": [
                ("dense8(h,w2,6,", "dense8(h,w2,7,"),
                ("dense6(j.context", "dense7(j.context"),
            ],
            "kernels.cjs": [("k === 6", "k === 7"), ("[2, 8, 6]", "[2, 8, 7]")],
        }.items():
            file = stage / file
            text = file.read_text(encoding="utf-8")
            for old, new in edits:
                if text.count(old) != 1:
                    raise ValueError(f"{file}: unexpected layout at {old}")
                text = text.replace(old, new)
            file.write_text(text, encoding="utf-8")
        template = Path("template.html").read_text(encoding="utf-8")
        template = template.replace("Studio Cats · Hybrid", "Studio Cats · Эксперимент")
        template = template.replace(
            "«Вариация» меняет свет, положение и детали.",
            "«Сменить фон» переключает восемь вариантов окружения. Котёнок может повторяться.",
        )
        template = template.replace(">Вариация</button", ">Сменить фон</button")
        template = template.replace(
            "total*(filter<0?3:1)", "total*8*(filter<0?3:1)"
        ).replace(" сочетаний ·", " сочетаний с фоном ·")
        template = template.replace(
            "(((n&32767)+1+Math.floor(Math.random()*32767))&32767)",
            "((((n&32767)&~224)|((n+32)&224))^(((n^(n+32))>>7)&1))",
        )
        template = template.replace(
            '+" · сид "+n', '+" · фон "+(1+((n>>5)&7))+" · сид "+n'
        )
        (stage / "template.html").write_text(template, encoding="utf-8")
        with (stage / "demo-test.cjs").open("a", encoding="utf8") as f:
            f.write("""
for (const seed of [0, 31, 127, 255, 16512, 218988, 524287]) {
  const light = require("./catalog.cjs")().light;
  els.seed.value = seed;
  const seen = new Set();
  for (let i=0; i<8; i++) {
    els.near.onclick();
    const next = Number(els.seed.value);
    seen.add((next >> 5) & 7);
    assert.equal(light(next), light(seed));
    assert.equal(next >> 8, seed >> 8);
  }
  assert.equal(seen.size,8);
  assert.equal(Number(els.seed.value),seed);
}
console.log("Eight backgrounds preserve the palette and subject code");
""")
        shutil.copy2(ROOT / "candidate.bin", stage / "student.bin")
        ids = json.loads(Path("keys.json").read_text())
        m.forward(ids).byte().cpu().numpy().tofile(stage / "expected.bin")
        for script in ["mint", "check", "check-bands", "gallery", "demo-test"]:
            subprocess.run(["node", script + ".cjs"], check=True, cwd=stage)
        for name in ("mint.png", "mint.json", "play.html"):
            shutil.copy2(stage / name, ROOT / name)


if __name__ == "__main__":
    verify()
