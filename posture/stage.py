"""Generate a standalone TON sandbox build from the common NFT and PNG code."""

from integer import ROOT, Integer, export
from data import PREV, DIRECT
from pathlib import Path
import shutil
import sys
import json


def patch_file(stage_dir, name, *edits):
    dest = stage_dir / name
    text = dest.read_text(encoding="utf8")
    for old, new in edits:
        if old not in text:
            raise ValueError(f"{name} no match {old}")
        text = text.replace(old, new)
    dest.write_text(text, encoding="utf8")


def file_span(stage_dir, name, start, end):
    s = (stage_dir / name).read_text(encoding="utf8")
    return s[s.index(start) : s.index(end, s.index(start))]


def stage(root=ROOT, *, both_styles=False, reference=Integer):
    from functools import partial

    STAGE = root / "sandbox"
    patch = partial(patch_file, STAGE)
    span = partial(file_span, STAGE)
    STAGE.mkdir(exist_ok=True)
    # Never verify a fresh checkpoint against a report from an older build.
    for pattern in (
        "warm.json",
        "warm-*.json",
        "results.json",
        "mint.json",
        "mint-*.json",
    ):
        for report in STAGE.glob(pattern):
            report.unlink()
    for pattern in (
        "*.cjs",
        "*.tolk",
        "cfg.boc",
        "keys.json",
        "palettes.json",
    ):
        for path in Path(".").glob(pattern):
            if path.name != "check-bands.cjs":
                shutil.copy2(path, STAGE / path.name)
    shutil.copy2(ROOT / "infer.cjs", STAGE / "infer.cjs")
    if both_styles:
        patch("infer.cjs", ("if(mode) seed &=", "seed &="), ("if(mode){x[0]", "{x[0]"))
    shutil.copy2(DIRECT / "local.cjs", STAGE / "local.cjs")
    shutil.copy2(root / "model.bin", STAGE / "student.bin")
    keys = json.loads(Path("keys.json").read_text())
    if not both_styles:
        prior = (PREV / "model.bin").read_bytes()
        combined = (STAGE / "student.bin").read_bytes()
        assert combined.startswith(prior) and combined[-192512:] != prior[-192512:]
    net = reference(root / "model.bin", both_styles=both_styles)
    net(keys).byte().cpu().numpy().tofile(STAGE / "expected.bin")
    patch(
        "kernels.cjs",
        ("[2, 8, 6]", "[4, 8, 16]"),
        (
            "  advance();",
            """  advance() + require("./local.cjs") +
  kernel(8).replace("fun dense8(", "fun pose(")
    .replace("var tail=beginCell().endCell(); var sum=0;",
             "var tail=input.beginParse().loadRef(); var sum=offset>>5;");""",
        ),
    )
    patch(
        "Generate.tolk",
        (
            span(
                "Generate.tolk",
                "        var weights=state.pages",
                "    sendTo(contract.getAddress()",
            ),
            (ROOT / "stages.tolk").read_text() + "\n",
        ),
        (
            "    image: cell",
            "    image: cell\n    phase: uint8\n    site: uint8\n    grid: Pages\n    nextGrid: Pages",
        ),
        ("197", "169"),
        (
            span("Generate.tolk", "fun render(", "fun finish("),
            (DIRECT / "band.tolk").read_text() + "\n",
        ),
        ("1450000000", "5690000000"),
    )
    if both_styles:
        patch(
            "Generate.tolk",
            ("seed<262144 ? seed : (seed&65535)", "seed&65535"),
            ("mode==1 && laneIndex<2", "laneIndex<2"),
        )
    nets = ", ".join(f"matrix({g},{d},{h})" for g, (d, h) in zip(reference.banks, reference.shapes))
    patch(
        "model.cjs",
        ("let at = 2048;", "let at = 256 + 63 * 32;"),
        (
            span("model.cjs", "const networks = ", "const format ="),
            f"const halves = [[{nets}], [{nets}]];\n",
        ),
        (
            span(
                "model.cjs",
                "  const table = Dictionary.empty(",
                "  pages.push(...dictionaryPages());",
            ),
            """
  const table = Dictionary.empty(Dictionary.Keys.Uint(8), Dictionary.Values.Cell());
  const cond = Dictionary.empty(Dictionary.Keys.Uint(8), Dictionary.Values.Cell());
  for(let i=0;i<256;i++) table.set(i,beginCell().storeUint(data[i],8).endCell());
  for(let i=0;i<63;i++) cond.set(i,beginCell().storeBuffer(data.subarray(256+32*i,288+32*i)).endCell());
  pages.push(beginCell().storeDict(table).storeDict(cond).endCell());
  for(const networks of halves){
  pages.push(networks[0](0),networks[1](0));
  for (let bank=0;bank<4;bank++) {
    pages.push(networks[2](bank));
    for(let i=0;i<16;i++)pages.push(networks[3](bank,i*64,64));
    pages.push(networks[4](bank),networks[5](bank),networks[6](bank));
  }
  }
""",
        ),
        (
            span("model.cjs", "if (at + 16384", "async function build"),
            'if(at !== data.length) throw Error("student size");\n',
        ),
        ("  pages.push(...dictionaryPages());", ""),
        (", dictionaryPages", ""),
        ("!== 197", "!== 169"),
    )
    patch(
        "test.cjs",
        ('toNano("1.45")', 'toNano("5.69")'),
        (
            "of ids.length ? ids : [0, 1, 2, 7]",
            'of process.argv.includes("--upload") ? [] : (ids.length ? ids : [0, 1, 2, 7])',
        ),
        (
            'dep ? "results.json" : "warm.json"',
            'dep ? "results.json" : "warm-"+samples[0].i+".json"',
        ),
        (
            "+cost < 1.45 && gas.length === 18",
            "+cost < 5.69 && Math.max(...gas) < 1000000",
        ),
    )
    patch(
        "check.cjs",
        (
            '["warm.json", "samples/"],',
            '...fs.readdirSync(".").filter(n=>/^warm-[0-9]+[.]json$/.test(n)).map(n=>[n,"samples/"]),',
        ),
    )
    patch(
        "Collection.tolk",
        ("1450000000", "5690000000"),
        ('"Direction".beginParse(), ((seed>>15)+1)', '"Seed".beginParse(), seed'),
    )
    patch("storage.cjs", ('toNano("1.45")', 'toNano("5.69")'))
    patch("collection.cjs", ('toNano("1.75")', 'toNano("5.99")'))
    patch(
        "mint.cjs",
        (
            "bc.random = Buffer.alloc(32, 11);",
            "bc.random = Buffer.alloc(32, Number(process.env.STUDIO_TEST_ENTROPY ?? 11));",
        ),
        ("Direction: String(1 + (seed >> 15))", "Seed: String(seed)"),
        ("+result.spent < 2", "+result.spent < 6.00"),
        ("+result.fees < 1.45", "+result.fees < 5.69"),
        ("gas.length === 18", "gas.length === 91"),
        (
            "Independent codebook reconstruction, without the on-chain checksum tables.",
            "Independent integer pixel reconstruction.",
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        export(
            ROOT / sys.argv[1],
            ROOT / "model.bin",
            float(sys.argv[2]) if len(sys.argv) > 2 else 1,
        )
    stage()