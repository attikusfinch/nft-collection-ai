"""Produce a self-contained comparison from the exported integer weights."""

import json
import io
import base64
import subprocess
from bench import m, ROOT, switch, rgb, reserved


def url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build():
    catalog = json.loads(
        subprocess.check_output(
            ["node", "-p", "JSON.stringify(require('./catalog.cjs')().scenes)"]
        ).decode("utf8")
    )
    scores = json.loads((ROOT / "metrics.json").read_text())
    audit = json.loads((ROOT / "audit.json").read_text())
    data = []
    for ix, scene in enumerate(m.scenes):
        # Same fur, direction and color palette across each row of four images.
        k = (ix * 7 + 11) % 16
        coat = ix % 3
        r = ix * 48 + coat * 16 + k
        start = next(j for j in range(4) if reserved(r, j))
        settings = [start, (start + 2) % 8, start + 4]
        seeds = [(k << 15) + 2048 + (j << 5) + (j >> 2) for j in settings]
        data.append(
            dict(
                title=catalog[scene][0],
                theme=3 * scene + coat,
                seeds=seeds,
                settings=settings,
                count=[s["scenes"][str(scene)]["packing"] for s in scores.values()],
            )
        )
    for old in [True, False]:
        switch(not old)
        ids = [
            (d["theme"], seed) for d in data for seed in d["seeds"][: 1 if old else 3]
        ]
        pictures = iter(rgb(m.forward(ids), ids))
        for d in data:
            if old:
                d["base"] = url(next(pictures))
            else:
                d["pics"] = [url(next(pictures)) for _ in range(3)]
    html = (ROOT / "show-template.html").read_text(encoding="utf8")
    (ROOT / "report.html").write_text(
        html.replace("/*data*/", json.dumps(data)).replace(
            "/*audit*/", json.dumps(audit)
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    build()
