"""Optional training losses for colour, style and seed-dependent geometry.

Features, eye positions and the auxiliary classifier are never exported.
Only real training images contribute classifier parameter gradients. The
two independent evaluation models are not involved.
"""
import torch
from torch import nn
from torch.nn import functional as F
from network import WITH_EXTRA


class Attributes(nn.Module):
    def __init__(self):
        super().__init__()
        # Each layer supplies a class token and local context on a 2x2 grid.
        # A bias towards position is useful for distinguishing left/right.
        self.input = nn.ModuleList(
            nn.Sequential(nn.Linear(384, 96), nn.LayerNorm(96), nn.SiLU())
            for _ in range(3))
        self.classifier = nn.Sequential(nn.Linear(3*5*96, 256), nn.LayerNorm(256),
                                        nn.SiLU(), nn.Dropout(.15),
                                        nn.Linear(256, sum(WITH_EXTRA)))

    def forward(self, features):
        out = []
        for layer, x in zip(self.input, features):
            v = layer(x)
            p = v[:, 1:].transpose(1, 2)
            side = int(p.size(2)**.5)
            context = F.adaptive_avg_pool2d(p.unflatten(2,(side,side)),2).flatten(1)
            out.extend((v[:,0],context))
        return self.classifier(torch.cat(out, 1))

    def loss(self, features, y):
        scores = self(features).float().split(WITH_EXTRA, 1)
        weights = (1.5,1,1,.65,.7,1.3)
        parts = [w*F.cross_entropy(s,y[:,i],label_smoothing=.02)
                 for i,(s,w) in enumerate(zip(scores,weights))]
        return torch.stack(parts).mean()


def geometry_loss(locator, fake, real):
    """Match the *distribution* of paired motion. No per-image target.

    Normalize the displacement in pixels, including both eye separation
    and tilt. Use bounded derivatives and suppress unreliable detections.
    Route the gradient through a low pass so it cannot encourage isolated
    high-contrast pixels that fool the landmark model.
    """
    with torch.autocast(device_type=fake.device.type, enabled=False):
        a = fake.float()
        smooth = F.avg_pool2d(a,5,1,2,count_include_pad=False)
        predicted = smooth+(a-smooth).detach()
        xy, conf = locator.locate(torch.cat((predicted,real.float())))
        delta = xy[:,1]-xy[:,0]
        center = xy.mean(1)
        # For a 30 px interocular distance, two pixels of vertical offset
        # correspond to about four degrees of rotation.
        vec = torch.cat((center,delta),1)
        good = ((conf.amin(1)>.65)&(delta[:,0]>14)&(delta[:,0]<48)&
                (delta[:,1].abs()<16)).float().detach()
        def displacements(v, valid):
            p,q = v.chunk(2)
            left,right = valid.chunk(2)
            d = (p-q).abs()*(left*right)[:,None]
            return torch.cat((d[:,:2]*.32,d[:,2:]*.42),1)
        est, obs = [displacements(u,v) for u,v in zip(vec.chunk(2),good.chunk(2))]
        # Soft tail compression prevents a single bad match from dominating.
        e,r = (3*torch.tanh(t.sort(0).values/3) for t in (est,obs))
        return F.smooth_l1_loss(e,r,beta=.22)


def pair_anchor(a, b):
    """Keep low frequency scene and colour, allow individual heads to move."""
    def feature(x):
        u,v = F.avg_pool2d(x.float(),8).chunk(2)
        return (u+v)*.5
    return (feature(a)-feature(b)).abs().mean()


def colour_loss(a, b):
    """Match regional luminance and coat tint without prescribing a palette."""
    def stats(x):
        x = F.avg_pool2d(x.float(),4)
        crop = x[:,:,11:21,9:23]
        y = .299*crop[:,0:1]+.587*crop[:,1:2]+.114*crop[:,2:3]
        colour = torch.cat((y,crop[:,0:1]-y,crop[:,2:3]-y),1)
        mean = colour.mean((2,3), keepdim=True)
        std = ((colour-mean).square().mean((2,3))+.001).sqrt()
        v = torch.cat((mean.flatten(1),std),1)
        p,q = v.chunk(2)
        return (p+q)*.5
    return F.l1_loss(stats(a),stats(b))
