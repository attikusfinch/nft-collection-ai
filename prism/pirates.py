"""Different subsets of RGB pixels prove different frames, never different poses."""

import hashlib
import json
from render import ROOT, read, models, t, D


@t.no_grad()
def run():
    tables, nets = read(ROOT / "palettes.json"), models()
    seen = set()
    for theme in (18, 19, 20):
        palette = t.tensor(tables[theme], device=D, dtype=t.uint8).view(4, 256, 3)
        for first in range(0, 524288, 1024):
            ids = [(theme, i) for i in range(first, first + 1024)]
            raw = nets[(first >> 15) & 1](ids)[:, ::4, ::4].long()
            s = t.arange(first, first + 1024, device=D)
            light = (s ^ (s >> 7) ^ (s >> 14)) & 3
            rgb = palette[light[:, None, None], raw].cpu().numpy()
            seen.update(hashlib.sha256(frame).digest() for frame in rgb)
        print(theme, len(seen), flush=True)
    assert len(seen) == 3 * 524288, "Compare matching subsamples at full resolution"
    report = dict(
        themes=[18, 19, 20],
        seeds=1572864,
        distinct_rgb=len(seen),
        sampled_rgb_pixels=1024,
    )
    (ROOT / "pirates.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
