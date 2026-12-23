"""Training-only eye supervision at native resolution.

Read *both* eyes jointly. The right window is reflected, so inconsistent
size, focus and highlights are visible to the same filters. Coordinates
are detached and used only for cropping, with no detector-score gradient.
Nothing is painted, corrected or approved by this code at mint.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as sn


@torch.no_grad()
def centers(locator, x):
    # When generated samples are still noise, a confident location is
    # unlikely. Keep the crops near a broad central prior in that case.
    xy, conf = locator.locate(x.detach())
    fallback = xy.new_tensor([[49,60],[79,60]])
    plausible = (xy[:,1,0]-xy[:,0,0]).unsqueeze(1).sub(28).abs()<18
    weight = ((conf-0.3)*2.5).clamp(0,1)*plausible
    return torch.lerp(fallback[None],xy,weight[:,:,None]).round().long()


def windows(x, pos, side=24):
    p = pos.reshape(-1,2).clamp(side//2, x.size(-1)-side//2)
    off = torch.arange(side,device=x.device)-side//2
    cols = p[:,0,None,None]+off[None,None,:]
    rows = p[:,1,None,None]+off[None,:,None]
    batch = torch.arange(len(x),device=x.device).repeat_interleave(2)[:,None,None]
    crops = x.permute(0,2,3,1)[batch,rows,cols]
    left,right = crops[::2],crops[1::2].flip(2)
    return torch.cat((left,right),3).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)


class EyeCritic(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        d = 6
        for i, width in enumerate((32,48,64,96)):
            kernel,stride = (4,2) if i else (3,1)
            blocks += [sn(nn.Conv2d(d,width,kernel,stride,padding=1)),nn.LeakyReLU(0.2)]
            d = width
        self.features = nn.Sequential(*blocks,nn.Flatten(),sn(nn.Linear(96*3*3,1)))

    def forward(self, crops):
        return self.features(crops).flatten()

    def loss(self, good, proposed):
        a,b = self(torch.cat((good,proposed.detach()))).chunk(2)
        return F.relu(1-a).mean()+F.relu(1+b).mean()


def eye_inputs(locator, prior, real, recon):
    a,b = centers(locator,torch.cat((real,prior.detach()))).chunk(2)
    jitter = torch.randint(-2,3,(len(real),1,2),device=real.device)
    good = windows(real,a+jitter)
    proposed = windows(prior,b+jitter)
    reconstruction = F.l1_loss(windows(recon,a+jitter),good)
    return good, proposed, reconstruction
