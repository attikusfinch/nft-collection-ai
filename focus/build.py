"""Add a shared 80→64→64 residual network to the Portrait sandbox."""

from face import Focus, HERE
from stage import stage, patch_file
from functools import partial


def build():
    stage(HERE, both_styles=True, reference=Focus)
    dest = HERE / "sandbox"
    patch = partial(patch_file, dest)
    base = (HERE / "model.bin").read_bytes()
    restore = (HERE / "restore.bin").read_bytes()
    assert len(restore) == 10752 + 480 * 577
    (dest / "student.bin").write_bytes(base + restore)
    (dest / "portrait.cjs").write_bytes((dest / "infer.cjs").read_bytes())
    patch(
        "infer.cjs",
        ("const header=", f"const baseSize={len(base)}; const header="),
        ("(bytes.length-header)", "(baseSize-header)"),
        ("return (x,y)=>", "return (x,y,skip)=>"),
        (
            "(dot*mult[j]+bias[j])/262144)",
            "(dot*mult[j]+bias[j])/262144)+(skip?skip[j]-128:0)",
        ),
        ("  return x;", (HERE / "restore-js.txt").read_text()),
    )
    patch(
        "model.cjs",
        (
            "if(at !== data.length)",
            "const hidden=matrix(1,80,64), correction=matrix(1,64,64);\nif(at+480*577 !== data.length)",
        ),
        (
            "  for (let light = 0;",
            (HERE / "append-js.txt").read_text() + "\n  for (let light = 0;",
        ),
        ("!== 169", "!== 231"),
    )
    patch(
        "kernels.cjs",
        ("[4, 8, 16]", "[4, 5, 8, 16]"),
        (
            "  advance() + require",
            """  kernel(4).replace("dense4(input:cell, weights:cell, chunks:int, mask:int)","correct(input:cell, weights:cell, chunks:int, mask:int, original:slice)")
    .replace("var tail=beginCell().endCell(); var sum=0;","var result=beginCell(); var inputPixels=original;")
    .replace("var packed=0;","")
    .replaceAll("min(63,","min(255,inputPixels.loadUint(8)-128+(")
    .replaceAll(">>18));",">>18)));")
    .replace("packed=(packed<<32)|(a<<16)|b; sum+=a+b;", "result.storeUint(a,8).storeUint(b,8);")
    .replace("tail=beginCell().storeUint(packed,246).storeRef(tail).endCell();","")
    .replace("return beginCell().storeUint(sum<<5,20).storeRef(tail).endCell();","return result.endCell();") +
  advance() + require""",
        ),
    )
    patch(
        "Generate.tolk",
        (
            "fun onInternalMessage",
            (HERE / "restore.tolk").read_text() + "\nfun onInternalMessage",
        ),
        ("state.count < 169", "state.count < 231"),
        ("state.count == 169", "state.count == 231"),
        ("165 + light", "227 + light"),
        (
            "            writeBand(mutate j);\n            j.nextGrid=[];\n            j.site=0;",
            "            restoreBand(mutate j,state.pages.mustGet(167+ordinal),state.pages.mustGet(165),state.pages.mustGet(166),mask);",
        ),
        ("5690000000", "7200000000"),
    )
    patch("test.cjs", ("5.69", "7.20"))
    patch("storage.cjs", ("5.69", "7.20"))
    patch("Collection.tolk", ("5690000000", "7200000000"))
    patch("collection.cjs", ("5.99", "7.50"))
    patch(
        "mint.cjs",
        ("6.00", "7.51"),
        ("5.69", "7.20"),
        ("gas.length === 91", "gas.length === 109"),
    )


if __name__ == "__main__":
    build()
