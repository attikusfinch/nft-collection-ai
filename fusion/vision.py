"""Training-only perceptual supervision from a frozen DINOv2-S encoder.

The three discriminator heads see different levels of a frozen network.
No generated image is selected, edited or filtered using these features
at inference. The evaluation model (OpenCLIP) is separate.
"""
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as sn
from vocabulary import CACHE

WEIGHTS = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
REV = "4610ca143709d58a633b6397a74412c2c3842454"
URL = f"https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/{REV}/model.safetensors"


def weights():
    path = CACHE/"torch/dinov2-small.safetensors"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=WEIGHTS)
    if sha256(path.read_bytes()).hexdigest() != WEIGHTS:
        raise RuntimeError("DINOv2 weights differ from the reference digest")
    return path


class Vision(nn.Module):
    """DINOv2 small. Native image samples with a small shared camera jitter."""
    def __init__(self, side=126):
        import timm
        from safetensors.torch import load_file
        super().__init__()
        assert 98 <= side <= 224 and side % 14 == 0
        self.side = side
        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False)
        net.load_state_dict(load_file(weights()), strict=True)
        net.set_input_size(img_size=side)
        self.net = net.eval().requires_grad_(False)
        self.register_buffer("mu", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("sigma", torch.tensor([.229,.224,.225]).view(1,3,1,1))
        u = (torch.arange(side)+.5)*(2/side)-1
        y,x = torch.meshgrid(u,u,indexing="ij")
        self.register_buffer("grid", torch.stack([x,y],-1)[None])

    def frame(self, n, closeup=0.):
        dev=self.grid.device
        r=torch.rand(n,1,1,3,device=dev)-.5
        field = self.grid*(.968+.12*r[...,2:])+r[...,:2]*.098
        if closeup:
            # A mix of full views and native face crops. The flag and
            # field are shared by both sides of the perceptual comparison.
            draw = torch.rand(n,1,1,1,device=dev)
            field = torch.where(draw<closeup,field*.66+r[...,:2]*.18,field)
        return field

    def forward(self, x, grid):
        x = F.grid_sample(x.float(), grid, padding_mode="reflection", align_corners=False)
        t = (.5+.5*x-self.mu)/self.sigma
        layers = self.net.get_intermediate_layers(
            t, n=[2,6,11], norm=False, return_prefix_tokens=True)
        # Compress outlier channels without any batch statistics. Keep the
        # same token order, including a single global token at position 0.
        features = []
        for patches, head in layers:
            v = torch.cat([head,patches],1).float()
            u = F.layer_norm(v, (v.size(2),))
            features.append(u / (1 + .08*u.abs()))
        return features


class TokenCritic(nn.Module):
    def __init__(self, d=384, width=128):
        super().__init__()
        self.inp = sn(nn.Linear(d, width))
        self.local = sn(nn.Linear(width, width))
        self.image = sn(nn.Linear(width*2,width))
        self.patch = sn(nn.Linear(width,1))
        self.global_score = sn(nn.Linear(width,1))

    def forward(self, features):
        t = F.leaky_relu(self.inp(features), .2)
        parts = t[:,1:]
        loc = F.leaky_relu(self.local(parts),.2)
        pooled = torch.cat([t[:,0],parts.mean(1)],1)
        g = F.leaky_relu(self.image(pooled),.2)
        # Score the average patch and the whole image with equal weight.
        return self.patch(loc).squeeze(2), self.global_score(g)


class Projected(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(TokenCritic() for _ in range(3))

    def forward(self, features):
        return [q for head,t in zip(self.heads,features) for q in head(t)]

    def loss(self, real, fake):
        scores = self([torch.cat([a,b.detach()]) for a,b in zip(real,fake)])
        losses = [F.relu(1-u).mean()+F.relu(1+v).mean() for u,v in (s.chunk(2) for s in scores)]
        return torch.stack(losses).mean()

    def penalty(self, fake):
        return -torch.stack([s.mean() for s in self(fake)]).mean()


def agreement(real, fake):
    """Semantic and regional alignment, allowing a different ear or eye position.

    A pair of draws shares all the words. Use the mean descriptor of both
    reference images for the overall semantic target. For local structure
    match patch tokens within each frame, relaxing the exact pixel alignment.
    The reverse direction penalizes leaving out parts of the reference.
    """
    terms = []
    with torch.autocast(device_type=real[0].device.type, enabled=False):
        for a,b in zip(real,fake):
            a,b = F.normalize(a.float(),dim=2), F.normalize(b.float(),dim=2)
            u,v = a[:,0].chunk(2)
            target = F.normalize(u+v,dim=1).repeat(2,1)
            global_score = (target*b[:,0]).sum(1).mean()
            match = torch.bmm(a[:,1:],b[:,1:].transpose(1,2))
            # A token can match a nearby token much better than it can
            # match the same location in an unrelated part of the scene.
            flex = .5*(match.amax(1).mean()+match.amax(2).mean())
            fixed = match.diagonal(dim1=1,dim2=2).mean()
            terms.append(1-(.31*global_score+.45*flex+.24*fixed))
    return torch.stack(terms).mean()
