"""Assemble a standalone generator, collection and tests using the shared pipeline."""

from network32 import HERE
from weights import Integer32
from stage import stage, patch_file, file_span
from functools import partial


def build():
    stage(HERE, both_styles=True, reference=Integer32)
    dest = HERE / "sandbox"
    patch = partial(patch_file, dest)
    tail = file_span(
        dest,
        "Generate.tolk",
        "        } else if (j.site<16)",
        "    sendTo(contract.getAddress()",
    )
    patch(
        "Generate.tolk",
        (tail, (HERE / "strip.tolk").read_text() + "\n"),
        ("j.nextGrid.mustGet(col)", "j.nextGrid.mustGet(48+col)"),
        ("169", "177"),
        ("82*", "86*"),
        ("20*(ordinal/15)", "21*(ordinal/15)"),
        ("165 + light", "173 + light"),
        ("5690000000", "8990000000"),
    )
    patch(
        "model.cjs",
        ("networks[6](bank)", "networks[6](bank),networks[7](bank)"),
        ("!== 169", "!== 177"),
    )
    patch(
        "local.cjs",
        (
            "function local(k) {\n  const last = k === 4;",
            "function local(k, last=false) {",
        ),
        ("fun conv${k}(", 'fun ${last?"detail":"conv"}${k}('),
        ("last?4:k/8", "last?1:Math.max(1,k/8)"),
        ("[16,8,4].map(local)", "[16,8,4].map(k=>local(k)).concat(local(4,true))"),
    )
    (dest / "portrait.cjs").write_bytes((dest / "infer.cjs").read_bytes())
    patch(
        "infer.cjs",
        ("[16,16,16]]", "[16,16,16],[32,16,4]]"),
        ("side===16", "side===32"),
        ("side===8?", "(side===8||side===32)?"),
        (
            "r<8;r++)z.set(output.subarray(r*8,r*8+8),128*(8*i+r)+8*j)",
            "r<4;r++)z.set(output.subarray(r*4,r*4+4),128*(4*i+r)+4*j)",
        ),
    )
    patch("test.cjs", ("5.69", "8.99"))
    patch("storage.cjs", ("5.69", "8.99"))
    patch("Collection.tolk", ("5690000000", "8990000000"))
    patch("collection.cjs", ("5.99", "9.29"))
    patch(
        "mint.cjs",
        ("6.00", "10.00"),
        ("5.69", "8.99"),
        ("gas.length === 91", "gas.length === 123"),
    )


if __name__ == "__main__":
    build()
