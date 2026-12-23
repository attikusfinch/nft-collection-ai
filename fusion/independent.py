"""Frozen external zero-shot classifier, separate from both training nets."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F
from judge import accuracy

NAMES=(
    ("a white kitten", "a black kitten", "an orange ginger tabby kitten", "a silver gray tabby kitten"),
    ("a kitten with bare ears, no hat", "a kitten wearing a golden royal crown",
     "a kitten wearing black round glasses", "a kitten wearing a purple wizard hat",
     "a kitten wearing a brown cowboy hat", "a kitten wearing a white chef's hat",
     "a kitten wearing red headphones", "a kitten in a black pirate's hat"),
    ("a kitten in outer space with planets and stars", "a kitten on a tropical beach, palm trees and ocean",
     "a kitten surrounded by pink roses", "a kitten among books in a library",
     "a kitten in a snowy winter forest", "a kitten surrounded by sunflowers",
     "a kitten with halloween pumpkins", "a kitten surrounded by neon city lights at night"),
    ("a kitten facing the viewer", "a kitten looking to the left", "a kitten looking to the right",
     "a kitten with its head tilted", "a kitten looking upwards"),
    ("a kitten with a bare neck and furry chest", "a kitten with a red knitted scarf around its neck",
     "a kitten in a blue bow tie", "a kitten with a golden bell on its green collar"),
    ("a painted storybook illustration of a kitten", "a 3D cartoon render of a kitten",
     "a realistic photograph of a kitten"),
)


class Clip:
    def __init__(self, device):
        import open_clip
        self.device=device
        self.net, _, self.pre = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
        self.net.eval()
        self.net.requires_grad_(False)
        labels = [s for row in NAMES for s in row]
        self.text=self.net.encode_text(open_clip.get_tokenizer("ViT-B-32")(labels).to(device), normalize=True)
        self.mean=torch.tensor(self.pre.transforms[-1].mean,device=device).view(1,3,1,1)
        self.std=torch.tensor(self.pre.transforms[-1].std,device=device).view(1,3,1,1)

    def features(self, frames):
        vectors=[]
        for batch in frames.split(64):
            x=F.interpolate(batch.to(device=self.device,dtype=torch.float32),size=224,mode="bicubic",antialias=True).clamp(0,255)/255
            x=(x-self.mean)/self.std
            with torch.autocast(device_type=self.device,dtype=torch.float16,enabled=self.device=="cuda"):
                vectors.append(self.net.encode_image(x, normalize=True).float())
        return torch.cat(vectors)

    def scores(self, images):
        return self.features(images)@self.text.T

    def measure(self, images, y):
        return accuracy(self.scores(images),y)
