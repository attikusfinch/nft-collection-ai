"""OpenCLIP prompt checks on the same 128px RGB files as the CPU quality gates."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from config import THEMES
from curate import analyze
from generate import path

LABELS = [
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
SCENES = [t // 3 for t in THEMES[::3]]


def read(s):
    return np.frombuffer(path(s).read_bytes(), dtype=np.uint8).reshape(128, 128, 3)


def margin(scores, i):
    return round(float(scores[i] - np.delete(scores, i).max()), 5)


def face_light(pic, box):
    """Check the eyes and muzzle instead of counting a bright background."""
    x, y, w, h = box
    if not w:
        return None
    gray = cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY)
    core = gray[y + h // 4 : y + 4 * h // 5, x + w // 6 : x + 5 * w // 6]
    low, high = np.percentile(core, [5, 97])
    return [round(float(low)), round(float(high))]


class Judge:
    def __init__(self, device="cpu"):
        import torch
        import open_clip

        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        self.device = device
        self.model, _, self.pre = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.model.eval()
        labels = ["a kitten " + LABELS[i] for i in SCENES] + [
            "a white kitten",
            "a black kitten",
            "a ginger orange tabby kitten",
            "a close up photo of an adorable kitten with clear eyes and ears",
            "a kitten",
            "a landscape with no animals",
            "objects with no animals",
            "a still life without animals",
            "a deformed scary alien",
        ]
        with torch.inference_mode():
            self.text = self.model.encode_text(
                open_clip.get_tokenizer("ViT-B-32")(labels).to(device), normalize=True
            )

    def score(self, items):
        import torch

        with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
            for i in range(0, len(items), 32):
                part = items[i : i + 32]
                pics = list(map(read, part))
                checks = (
                    list(pool.map(analyze, pics))
                    if self.device == "cpu"
                    else pool.map(analyze, pics)
                )
                batch = torch.stack(
                    [self.pre(Image.fromarray(pic)) for pic in pics]
                ).to(self.device)
                scores = (
                    (self.model.encode_image(batch, normalize=True) @ self.text.T)
                    .cpu()
                    .numpy()
                )
                for s, pic, check, p in zip(part, pics, checks, scores, strict=True):
                    ix = SCENES.index(s["theme"] // 3)
                    yield dict(
                        s,
                        **check,
                        light=face_light(pic, check["box"]),
                        scene=margin(p[:20], ix),
                        coat=margin(p[20:23], s["theme"] % 3),
                        guess=SCENES[int(p[:20].argmax())],
                        rank=int((p[:20] > p[ix]).sum()) + 1,
                        cat=round(float(p[23:25].mean() - p[25:].max()), 5),
                    )
