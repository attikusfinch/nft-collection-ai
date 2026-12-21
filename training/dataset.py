import json, os
from pathlib import Path
import torch as t, numpy as np
from torch.nn import functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
t.set_num_threads(5)
t.manual_seed(319)
D = "cuda"


def phi(x):
    x = x[:, None]
    lo = F.avg_pool2d(x, 8).flatten(1)
    lo = F.normalize(lo - lo.mean(1, keepdim=True))
    sobel = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    a, b = F.conv2d(
        F.pad(x, (1, 1, 1, 1), "reflect"), t.stack([sobel, sobel.T])[:, None]
    ).unbind(1)
    mag = (a * a + b * b).sqrt()
    orient = (t.atan2(b, a) * 4 / np.pi).round().long() % 4
    hog = F.avg_pool2d(t.stack([mag * (orient == i) for i in range(4)], 1), 16).flatten(
        1
    )
    return t.cat([lo, F.normalize(hog)], 1) / 2**0.5


def count(d, tau):
    ok = np.ones(len(d), bool)
    accepted = []
    for ix in range(len(d)):
        if ok[ix]:
            accepted.append(ix)
            ok &= d[ix] > tau
    return len(accepted)


def quant(x):
    return [round(float(z), 4) for z in np.quantile(x.cpu().numpy(), [0.05, 0.5, 0.95])]


labels = [
    "lying down on a blanket",
    "sitting upright",
    "standing or walking on all four paws",
    "on the moon with a planet in the sky",
    "eating food from a bowl",
    None,
    "wearing a pirate hat",
    "in a chef hat baking a cake",
    "wearing DJ headphones",
    "in a library on a pile of books",
    "in a wicker basket with flowers",
    "in the snow in a scarf",
    "wearing a royal crown",
    "in a pointed wizard hat",
    "in an astronaut helmet",
    "among yellow sunflowers",
    "in a cowboy hat",
    "with a Halloween pumpkin",
    "wearing glasses",
    "with pink roses",
    "in a cardboard box",
]
scenes = [i for i, p in enumerate(labels) if p]
themes = [3 * s + i for s in scenes for i in range(3)]


@t.no_grad()
def collect():
    if Path("pool.npz").exists():
        return
    pics = []
    seen = set()
    names = []
    ids = []
    for group, pattern in [("flux", "f*"), ("flow", "*"), ("voyages", "pick-*")]:
        for f in sorted(Path("../" + group + "/training/data").glob(pattern + ".rgb")):
            stem = f.stem.split("-")
            i = int(stem[1] if stem[0] in ("candidate", "pick", "xl") else stem[0][1:])
            if group == "voyages" or stem[0] == "pick":
                if 18 <= i <= 26:
                    i = 18 + (i % 3)
                elif 28 <= i <= 30:
                    i = 18 + (i - 28)
                elif i < 18:
                    i += 45
                else:
                    continue
            if i not in themes:
                continue
            raw = f.read_bytes()
            if raw in seen:
                continue
            seen.add(raw)
            imgs = np.frombuffer(raw, "u1").reshape(128, 128, 3)
            if imgs.std() < 4:
                continue
            y = np.rint((imgs * np.array([0.299, 0.587, 0.114])).sum(-1)).astype("u1")
            pics.append(y)
            ids.append(i)
            names.append(f.name)
    print(len(ids), min(ids.count(i) for i in themes))
    np.savez("pool.npz", x=np.stack(pics), ids=ids, names=names)


def pool():
    collect()
    src = np.load("pool.npz")
    return t.tensor(src["x"], device=D).float(), src["ids"], src["names"]


def clip_model():
    import open_clip

    model, _, pre = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=D
    )
    model.eval()
    text = model.encode_text(
        open_clip.get_tokenizer("ViT-B-32")(
            ["a kitten " + labels[s] for s in scenes]
        ).to(D),
        normalize=True,
    )
    return model, pre, text


@t.no_grad()
def select():
    x, ids, names = pool()
    model, pre, text = clip_model()
    from PIL import Image
    from itertools import islice

    pal = json.loads(Path("palettes.json").read_text())
    sims = []
    for k in range(0, len(x), 48):
        images = []
        for i, y in zip(ids[k : k + 48], x[k : k + 48].byte().cpu().numpy()):
            pix = np.array(pal[i][0], "u1").reshape(256, 3)[y]
            images.append(pre(Image.fromarray(pix)))
        sims.append(model.encode_image(t.stack(images).to(D), normalize=True) @ text.T)
    scores = t.cat(sims).cpu().numpy()
    feats = t.cat([phi(b) for b in x.split(128)]).cpu().numpy()
    choice = []
    for s in scenes:
        old = []
        for c in range(3):
            i = 3 * s + c
            group = np.where(ids == i)[0]
            a = scores[group]
            target = scenes.index(s)
            margin = a[:, target] - np.delete(a, target, axis=1).max(1)
            quality = margin.clip(-0.06, 0.03) * 4 + a[:, target] * 2
            by = feats[group]
            for j in range(32):
                dist = (1 - by @ feats[old].T).min(1) if old else np.zeros(len(by))
                best = group[np.argmax(quality + np.clip(dist, 0, 0.52))]
                assert best not in old
                choice.append(int(best))
                old.append(best)
                quality[group == best] = -10
    Path("prior.json").write_text(json.dumps(choice))
    print(len(choice), "selected")


if __name__ == "__main__":
    select()
