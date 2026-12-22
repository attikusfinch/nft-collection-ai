"""Integer reference and the indexed TON palettes for both candidates."""

from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(1, str(PARENT / "variety"))
import select_seeds as previous  # noqa: E402,F401
from select_seeds import Focus, D, t, features, m, probe, score, hits  # noqa: E402,F401
from compare import rgb, details, classify  # noqa: E402,F401
from benchmark import distances  # noqa: E402,F401
from face import predict  # noqa: E402,F401


def read(p):
    return json.loads(p.read_text())


def prism_colors():
    import evaluate

    table = read(ROOT / "palettes.json")
    evaluate.pal = {
        i: np.asarray(table[i], dtype="u1").reshape(4, 256, 3) for i in m.themes
    }


def models():
    return [Focus(ROOT / k / "model.bin") for k in ("a", "b")]


@t.no_grad()
def render(nets, ids):
    theme, seed = np.asarray(ids).T
    x = t.empty(len(ids), 128, 128, device=D)
    for bank in range(2):
        ii = np.flatnonzero(((seed >> 15) & 1) == bank)
        if len(ii):
            x[ii] = predict(
                nets[bank], [(int(theme[i]), int(seed[i])) for i in ii]
            ).float()
    return x


@t.no_grad()
def old(nets, ids):
    return previous.render(nets, *np.asarray(ids).T)


def targets():
    sys.path.insert(1, str(PARENT / "corpus"))
    from config import OUTPUT

    with np.load(OUTPUT / "train.npz") as f:
        x = f["x"]
        ids = f["ids"]
        seeds = f["seeds"]
    tables = []
    for bank in ("a", "b"):
        d = read(ROOT / bank / "references.json")
        ix = np.asarray(d["ids"])
        assert (ids[ix] == np.asarray(m.themes)[:, None]).all()
        assert seeds[ix].tolist() == d["seeds"]
        tables.append(x[ix])
    # Slots 0/1 share their style and alternate banks. Bit 18 selects the branch.
    return t.tensor(
        np.stack(tables, 2)[:, [0, 2, 4, 6, 1, 3, 5, 7]].reshape(60, 16, 128, 128),
        device=D,
    ).float()


if __name__ == "__main__":
    keys = read(PARENT / "spectrum/keys.json")
    y = render(models(), keys)
    assert y.shape == (960, 128, 128)
    y.byte().cpu().numpy().tofile(ROOT / "expected.bin")
    print("Integer reference", len(keys))
