"""A 4x subpixel projection sharing fine luminance between color channels.

Each hidden site predicts sixteen full-resolution detail values and twelve
coarse color offsets. There are no image tiles or palettes. Export expands
these 28 filters into 48 ordinary RGB filters so the scalar implementation
does not have to know about the optimization. TVM proves and reverses this
algebraic expansion at compile time.
"""
import torch
from torch import nn
from torch.nn import functional as F
from network import shifted, training_clamp


def groups(device):
    i = torch.arange(16, device=device)
    return (i // 8)*2 + (i % 4)//2


def expand(rows):
    assert len(rows) == 28
    ids = groups(rows.device)
    return torch.cat([rows[:16] + rows[16 + 4*c + ids] for c in range(3)])


class Coupled(nn.Module):
    def __init__(self, d, s, shift):
        super().__init__()
        assert s == 32
        self.d, self.n, self.size, self.shift = d, 3, s, shift
        self.growth, self.up, self.last = 4, True, True
        self.factors = self.bn = None
        self.mix = nn.Conv2d(d, 28, 1, bias=True)
        nn.init.kaiming_normal_(self.mix.weight)
        with torch.no_grad():
            self.mix.weight.mul_(0.24)
            self.mix.bias.zero_()

    @torch.no_grad()
    def smooth(self):
        for w in (self.mix.weight[:16], *self.mix.weight[16:].split(4)):
            w.copy_(w[0:1].clone()*0.96 + w*0.04)

    def forward(self, x, y):
        h = self.mix(shifted(x, self.shift))
        detail = F.pixel_shuffle(h[:, :16], 4)
        colors = F.interpolate(F.pixel_shuffle(h[:, 16:], 2), scale_factor=2, mode="nearest")
        return training_clamp(detail + colors,-1,1,getattr(self,"leak",0.) if self.training else 0.)


@torch.no_grad()
def project_training(images):
    # A critic must see real examples with the same chroma bandwidth.
    for batch in images.split(64):
        x = batch.float()
        t = x - F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="nearest")
        y = t[:,0:1]*0.299 + t[:,1:2]*0.587 + t[:,2:3]*0.114
        batch.copy_((x - t + y).round().clamp(0,255).byte())


@torch.no_grad()
def preserve(layer, basis):
    # Quantize before expanding. One power of two for the twelve outputs
    # in each 2x2 group guarantees integer separability. Mean correction
    # and output biases remain independent.
    ids = groups(basis.device)
    group = ids.repeat(3)
    src = torch.cat([ids, torch.arange(4,device=ids.device).repeat(3)])
    original = layer.w.detach().clone()
    bias = layer.b.detach().clone()
    layer.projection = (basis.detach().clone(),original,bias)
    for _ in range(8):
        k = torch.stack([layer.k[group == j].min() for j in range(4)])
        scale = torch.exp2(k[src])[:, None, None]
        current = expand((basis*scale).round()/scale)
        adjust = ((original - current) * layer.center).sum(2)
        layer.w.copy_(current)
        layer.b.copy_(bias + adjust[None])
        layer.k.copy_(k[group])
        layer.certify()
        if torch.equal(layer.k, k[group]):
            return
    raise ValueError("unable to preserve coupled head")
