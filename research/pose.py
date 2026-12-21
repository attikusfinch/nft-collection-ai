"""Hold out the exact twenty original directions and their same-source siblings."""

import json
import sys
from tempfile import TemporaryDirectory
import numpy as np
from bench import ROOT, train, m, switch, classify, grid, rgb
from compose import fit, keys


def split():
    order = np.load(ROOT / "masks.npz")["order"]
    filenames = np.load("pool.npz")["names"][order]
    families = [
        "-".join(n.split("-")[:2]) if n.startswith("r") else n for n in filenames
    ]
    held = train.split().flatten().cpu().numpy() == 0
    removed = set(np.array(families)[held])
    exclude = np.array([f in removed for f in families])
    return held, exclude


def run(shared=False):
    tag = "aligned" if shared else "pose"
    held, exclude = split()
    ids = [(i, (k << 15) + 16512) for (i, k), use in zip(keys, held) if use]
    assert len(ids) == 20
    result = {"excluded": int(exclude.sum()), "evaluated": len(ids)}
    with TemporaryDirectory(dir=ROOT) as folder:
        path = folder + "/held.bin"
        switch(True)
        fit(6000, exclude, path, shared=shared)
        clip = m.clip_model()
        pictures = []
        for name, file in [("full", ROOT / "candidate.bin"), ("held", path)]:
            m.model, m.book = m.load(file)
            y = m.forward(ids)
            result[name] = int(classify(y, ids, clip).sum())
            pictures.append(rgb(y, ids))
        grid([p[i] for i in range(20) for p in pictures], 8, tag + ".png")
    (ROOT / (tag + ".json")).write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run("--shared" in sys.argv)
