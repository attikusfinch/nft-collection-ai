"""Certify distinct RGB samples for every seed and coat of the pirate scene. Abort on ties."""

import hashlib
from compare_more import ROOT, Focus, t, json, write, D


@t.no_grad()
def run():
    pages = json.loads((ROOT / "draws.json").read_text())["palettes"]
    seen = [set(), set()]
    for theme in (18, 19, 20):
        palette = t.tensor(pages[theme], dtype=t.uint8, device=D).view(4, 256, 3)
        mask = json.loads((ROOT / "guard.json").read_text())["mask"][
            theme - 3 * (theme >= 18)
        ]
        nets = [Focus(ROOT.parent / "focus/model.bin"), Focus(ROOT / "model.bin")]
        for slot in range(16):
            for first in range(slot * 32768, (slot + 1) * 32768, 1024):
                ids = [(theme, j) for j in range(first, first + 1024)]
                s = t.arange(first, first + 1024, device=palette.device)
                light = (s ^ (s >> 7) ^ (s >> 14)) & 3

                def digest(i):
                    x = nets[i](ids)[:, ::4, ::4].long()
                    rgb = palette[light[:, None, None], x].cpu().numpy()
                    return [hashlib.sha256(a).digest() for a in rgb]

                full = digest(slot & 1)
                selected = full if not slot & 1 or mask[slot >> 1] else digest(0)
                seen[0].update(full)
                seen[1].update(selected)
            print(theme, slot, len(seen[0]), len(seen[1]), flush=True)
    result = dict(
        themes=[18, 19, 20],
        seeds=1572864,
        sampled_rgb_pixels=1024,
        spectrum=len(seen[0]),
        filtered=len(seen[1]),
    )
    assert len(seen[0]) == len(seen[1]) == 1572864, (
        "Matching sampled pixels require a full-frame comparison"
    )
    write("all-pirates.json", result)


if __name__ == "__main__":
    run()
