"""Bundle the offline viewer and the assembled Prism Sandbox, without wallet keys."""

import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
dest = root / "Prism.zip"
temp = root / "Prism.build.zip"
with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name in (
        "README.md play.html pairs.html scores.json joint.json pirates.json colors.json "
        "warm.json results.json storage.json mint.json mint.png mint-10.json mint-10.png "
        "admin.json withdraw.json test-withdraw.cjs test-price.cjs test-pending.cjs "
        "test-admin.cjs withdraw-body.cjs a/references.json b/references.json "
        "a/restoration.json b/restoration.json queue.json"
    ).split():
        z.write(root / name, name)
    for name in (
        "collection.cjs variety.cjs model.cjs test.cjs storage.cjs infer.cjs "
        "mint.cjs indexed-png.cjs kernels.cjs palette.cjs format.cjs catalog.cjs "
        "Generate.tolk Item.tolk Collection.tolk queue.json student.bin cfg.boc "
        "keys.json palettes.json expected.bin"
    ).split():
        z.write(root / "sandbox" / name, "sandbox/" + name)
    z.write(root.parent / "compact/sandbox/infer.cjs", "compact/sandbox/infer.cjs")
    manifest = json.loads((root.parent / "package.json").read_text())
    z.writestr(
        "package.json",
        json.dumps(
            dict(
                name="studio-cats-prism",
                private=True,
                dependencies=manifest["dependencies"],
            ),
            indent=2,
        ),
    )
with zipfile.ZipFile(temp) as z:
    assert z.testzip() is None
    assert json.loads(z.read("withdraw.json"))["generator"]["remaining"] == "1"
    assert z.getinfo("sandbox/student.bin").file_size == 6138240
temp.replace(dest)
print(dest, dest.stat().st_size)
