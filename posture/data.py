"""Rank the training split by scene, cat and viewpoint, without held-out families."""

import sys
from pathlib import Path
from PIL import Image
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "layout"
DIRECT = ROOT.parent / "direct"
sys.path[1:1] = [str(PREV), str(DIRECT)]
from model import base, training_data, t, D  # noqa: E402


def show(x, path, width=8):
    x = x.view(-1, width, 128, 128).transpose(1, 2).reshape(-1, 128 * width)
    Image.fromarray((x.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(
        ROOT / path
    )


@t.no_grad()
def run():
    import open_clip

    x, c, curated, keep = training_data()
    model, _, scene = base.clip_model()
    text = open_clip.get_tokenizer("ViT-B-32")(
        [
            "a full body side view of a kitten in profile looking sideways",
            "a kitten walking to the side, in profile, with its tail and paws visible",
            "a portrait of a kitten looking straight at the camera",
            "a small cute fluffy kitten",
            "a toy figure of a person",
            "a landscape without animals",
            "a drawing of a cat logo icon",
        ]
    ).to(D)
    text = model.encode_text(text, normalize=True)
    model.visual.half()
    mean = t.tensor([0.48145466, 0.4578275, 0.40821073], device=D)
    std = t.tensor([0.26862954, 0.26130258, 0.27577711], device=D)

    def features(a):
        y = F.interpolate(
            a[:, None] * 0.5 + 0.5, size=224, mode="bicubic", align_corners=False
        )
        y = (y - mean[None, :, None, None]) / std[None, :, None, None]
        return F.normalize(model.visual(y.half()).float())

    feat = t.cat([features(a) for a in x.split(64)])
    p = feat @ text.T
    byscene = feat @ scene.T
    label = c // 3 - (c >= 18).long()
    relevance = byscene.gather(1, label[:, None])[:, 0] - byscene.mean(1)
    cat = p[:, 3] - p[:, 4:].amax(1)
    angle = p[:, :2].mean(1) - p[:, 2]
    out = []
    for k in base.themes:
        ix = t.where(c == k)[0]
        quality = (
            relevance[ix]
            + 0.72 * cat[ix]
            + 0.006 * t.tensor(curated[ix.cpu().numpy()], device=D)
        )
        utility = quality + angle[ix] * 0.95
        seq = ix[utility.argsort(descending=True)[:16]]
        out.append(seq)
    ids = t.stack(out)
    t.save(
        dict(ids=ids, feat=feat, angle=angle, keep=t.as_tensor(keep)),
        ROOT / "ranked.pt",
    )
    show((x[ids[::3, :6]].flatten(0, 1) + 1) / 2, "stepSide.png", 6)
    print(len(x), float(angle.mean()), float(angle[ids[:, :6]].mean()))


if __name__ == "__main__":
    run()
