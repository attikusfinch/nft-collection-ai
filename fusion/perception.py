"""Optional training loss from independent ImageNet features.

No dependency of the integer generator, TVM runtime, or evaluation.
The first use of --perceptual downloads the official torchvision weights
into the local training cache. All generator data stays local.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from vocabulary import CACHE


class ImageFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights
        weights = SqueezeNet1_1_Weights.IMAGENET1K_V1
        model = squeezenet1_1(weights=None)
        state = torch.hub.load_state_dict_from_url(
            weights.url, model_dir=str(CACHE/"torch"), map_location="cpu",
            check_hash=True, progress=False, weights_only=True)
        model.load_state_dict(state, strict=True)
        self.convs = model.features[:12].eval().requires_grad_(False)
        self.register_buffer("center", torch.tensor(weights.transforms().mean).reshape(1,3,1,1))
        self.register_buffer("scale", torch.tensor(weights.transforms().std).reshape(1,3,1,1))

    def forward(self, predicted, target):
        x = torch.cat((predicted, target))
        x = ((x.float()*0.5+0.5)-self.center)/self.scale
        x = x.contiguous(memory_format=torch.channels_last)
        loss = torch.zeros((), device=x.device)
        for k, layer in enumerate(self.convs):
            x = layer(x)
            if k in (1, 4, 7, 11):
                a,b = x.float().chunk(2)
                loss = loss + (1-F.cosine_similarity(a,b,dim=1)).mean()
        return loss*0.25


if __name__ == "__main__":
    t = ImageFeatures()
    x = torch.rand(4,3,64,64).requires_grad_(True)
    y = torch.rand_like(x)
    loss = t(x,y)
    loss.backward()
    print("size", sum(p.numel() for p in t.parameters()), "self",float(t(x,x).detach()),
          "random",float(loss.detach()),"gradient",float(x.grad.abs().sum()))
