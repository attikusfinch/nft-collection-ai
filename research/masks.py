"""Prepare soft foreground targets offline. Run from the repository root."""

from pathlib import Path
import hashlib
import urllib.request
import json
import cv2
import numpy as np

root = Path(__file__).parent
path = root / "u2netp.onnx"
if not path.exists():
    urllib.request.urlretrieve(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        path,
    )
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
)
cv2.setNumThreads(6)
net = cv2.dnn.readNetFromONNX(str(path))
x = np.load("pool.npz")["x"]
order = (
    np.array(json.loads(Path("prior.json").read_text())).reshape(60, 32)[:, :16].ravel()
)
out = []
for i, j in enumerate(order):
    y = cv2.resize(x[j], (320, 320)).astype("f") / max(1, x[j].max())
    inp = np.stack(
        [(y - m) / s for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    net.setInput(inp[None])
    p = net.forward("1959")[0, 0]
    p = (p - p.min()) / max(1e-6, p.max() - p.min())
    out.append(np.rint(cv2.resize(p, (128, 128)) * 255).astype("uint8"))
    if (i + 1) % 120 == 0:
        print(i + 1, flush=True)
np.savez_compressed(root / "masks.npz", order=order, masks=out)
