"""Localize both eyes during training. No part of this net is exported.

All coordinates are in the native 128px frame, left to right as viewed.
A pair of softmax heatmaps is supervised by annotations on training data.
This detector is a training aid and is not an independent quality judge.
"""
import torch
from torch import nn
from torch.nn import functional as F

from vocabulary import CACHE


class Locator(nn.Module):
    def __init__(self, landmarks=2):
        super().__init__()
        assert landmarks in (2, 4)
        def block(a,b,k=3,stride=1,pad=1,dilation=1):
            return nn.Sequential(nn.Conv2d(a,b,k,stride,pad,dilation=dilation,bias=False),
                                 nn.BatchNorm2d(b),nn.SiLU())
        self.down = nn.Sequential(block(3,16,4,2),block(16,32,4,2))
        self.local = nn.Sequential(block(34,32), block(32,32), block(32,32,3,1,2,2),
                                   block(32,32), block(32,32,3,1,2,2))
        self.out = nn.Conv2d(32,landmarks,1)
        axis = torch.arange(32)*4 + 1.5
        y,x = torch.meshgrid(axis,axis,indexing="ij")
        self.register_buffer("points", torch.stack((x,y),dim=-1).view(1,1,-1,2))

    def forward(self,x):
        h = self.down(x)
        xy = (self.points.view(1,32,32,2).permute(0,3,1,2)-63.5)/32
        z = torch.cat((h,xy.expand(len(x),-1,-1,-1).to(h.dtype)),1)
        z = self.local(z.contiguous(memory_format=torch.channels_last))
        return self.out(z).float().flatten(2)

    def targets(self, positions):
        distance2 = (self.points-positions[:,:,None]).square().sum(3)
        return F.softmax(distance2*(-0.5/2.15**2), dim=2)

    def locate(self, x):
        scores = self(x)
        probabilities = scores.softmax(2)
        mode = scores.argmax(2)
        anchor = self.points[0,0][mode]
        mask = (self.points-anchor[:,:,None]).square().sum(3) <= 9**2
        hood = probabilities*mask
        conf = hood.sum(2).clamp_min(1e-9)
        p = (hood[:,:,:,None]*self.points).sum(2)/conf[:,:,None]
        return p,conf


def load_locator(device, path=CACHE/"eyes.pt"):
    saved = torch.load(path,map_location=device,weights_only=True)
    model = Locator(saved["model"]["out.weight"].size(0)).to(device, memory_format=torch.channels_last)
    model.load_state_dict(saved["model"])
    model.digest = saved["digest"]
    return model.eval().requires_grad_(False)
