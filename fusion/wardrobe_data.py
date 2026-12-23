"""Independent examples for eight new factors. No new hat/neck pair seen together."""
import numpy as np
from vocabulary import CACHE, COATS, GEAR, WORLD, STYLES, VIEWS
from extra_data import NECK
from teacher_data import encode, render, sheet, teacher

ROOT = CACHE / "wardrobe"
HATS = (*GEAR,
    "wearing a bright red Santa hat with a fluffy white brim and a white pompom",
    "wearing a wreath of big pink roses and green leaves across the top of its head",
    "wearing a tall black gentleman's top hat with a bright red satin ribbon around the brim",
    "wearing a lime green ribbed knitted beanie hat with a green pompom")
COLLARS = (*NECK,
    "A necklace of large white round glossy pearls hangs around its neck.",
    "It wears a purple triangular cowboy bandana around its neck pointing down under its chin.",
    "A thick Hawaiian lei of bright orange and yellow flowers surrounds its neck.",
    "A large shiny red heart pendant hangs from a gold necklace under its chin.")

def dataset():
    rng = np.random.default_rng(1783)
    for i in range(96):
        for j in range(8):
            h = 8 + j if j < 4 else rng.integers(8)
            n = rng.integers(4) if j < 4 else j
            b = rng.choice([k for k in range(8) if k != (3*h + 2) % 8])
            c, v, s = rng.integers(4), rng.integers(4), rng.integers(3)
            yield (c, h, b, [0,1,3,4][v], n, s), (
                f"{STYLES[s]} A single adorable baby {COATS[c]} kitten {HATS[h]}, "
                f"{WORLD[b]}. {COLLARS[n]} {VIEWS[v]} Centered chest-up portrait, "
                "the whole head, ears and neck visible. Both eyes open. Full background. No text.")

if __name__ == "__main__":
    y, prompts = zip(*dataset())
    emb = encode(list(prompts), ROOT)
    pipe = teacher.decoder()
    pipe.set_progress_bar_config(disable=True)
    for i in range(0, len(y), 32):
        path = ROOT / f"part-{i:04}.npz"
        if path.exists():
            continue
        x = np.concatenate([render(pipe, emb, list(range(k,k+8)), np.arange(k,k+8)+82015000, 256)
                            for k in range(i,i+32,8)])
        np.savez(path, x=x, y=y[i:i+32])
        if not i:
            sheet(x,8,ROOT/"teacher.png")
        print("rendered", i+32, flush=True)
