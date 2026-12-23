"""A learned head projecting features directly into 8x8 cosine transforms.

DCT/colour conversion below represent the decoder during training only.
The deployed network computes all predicted coefficients and the contract
emits standard JPEG bytes. No term is specific to a predefined image.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

YQ = [16,12,12,8,8,8,6,7,7,6,5,6,6,5,5,4,4,4,5,4,4,3,3,4,4,3,3,3,3,2,3,3,3,3,2,2]
CQ = [16,8,8,4,4,4,3,3,3,3,2,3,3,3,2,2,2,2,2,2,2]
ZIG = [i*8+k-i for k in range(15)
       for i in (range(8) if k%2 else reversed(range(8))) if 0<=k-i<8]


def layout(spec):
    y, c = spec[:2]
    assert 1<=y<=64 and 1<=c<=64
    bands = [(0,0),(1,0),(2,0)]
    for j,n in enumerate((y,c,c)):
        bands.extend((j,k) for k in range(1,n))
    q = [(YQ if not j else CQ) for j,k in bands]
    return [(j,k,row[k] if k<len(row) else 2) for (j,k),row in zip(bands,q)]


def basis(spec):
    a = torch.arange(8, dtype=torch.float64)
    cos = torch.cos(a[:,None]*(a+0.5)*(math.pi/8))*0.5
    cos[0] /= math.sqrt(2)
    channels = torch.eye(3, dtype=torch.float64)
    base, gains = [], []
    for channel,f,q in layout(spec):
        i,j = divmod(ZIG[f],8)
        w = cos[i,:,None]*cos[j]
        base.append(w*channels[channel,:,None,None]*q)
        # Scale each output neuron's learning rate by the typical range of
        # the signed coefficient. Folding absorbs this factor at export.
        gains.append((28 if not channel else 16) if not f else
                     (10 if f<=2 else 8 if f<=5 else 6 if f<=14 else 5))
    return (torch.stack(base,3).float().reshape(192,-1,1,1), torch.tensor(gains).float())


def rgb_of(bands,table,leak=0.):
    # Input in signed integer coefficient units, before the level shift.
    # Stay in fp32 for rounding at luma and chroma boundaries.
    with torch.autocast(device_type=bands.device.type, enabled=False):
        from network import training_clamp
        pixels = training_clamp(F.pixel_shuffle(F.conv2d(bands.float(),table),8),-128,127,leak)
        rounded = pixels+(pixels.round()-pixels).detach()
        y,b,r = rounded.unbind(1)
        rgb = torch.stack((y+1.402*r, y-0.344136*b-0.714136*r, y+1.772*b),1)
        return training_clamp((rgb+0.5)/127.5,-1,1,leak)


class Spectral(nn.Module):
    def __init__(self,d,size,shift,spec):
        super().__init__()
        assert size==(32 if len(spec)==3 else 16)
        self.spectrum=tuple(spec)
        self.n=len(layout(spec))
        self.d, self.size, self.shift = d,size,shift
        self.up=False
        self.last=True
        self.factors=self.bn=None
        self.mix=nn.Conv2d(d,self.n,1,bias=True)
        nn.init.kaiming_normal_(self.mix.weight)
        with torch.no_grad():
            self.mix.weight.mul_(0.15)
            self.mix.bias.zero_()
        matrix,gains=basis(spec)
        self.register_buffer("matrix",matrix,persistent=False)
        self.register_buffer("gain",gains,persistent=False)

    def forward(self,x,y):
        from network import shifted, training_clamp
        x=shifted(x,self.shift) if self.shift else x
        leak=getattr(self,"leak",0.) if self.training else 0.
        u=training_clamp(self.mix(x).float()*self.gain[None,:,None,None],-64,63,leak)
        return rgb_of(u+(u.round()-u).detach(),self.matrix,leak)


def project_filters(spec):
    """RGB (level shifted by 128) to unrounded coefficient units."""
    channels = torch.tensor([[.299,.587,.114],[-.168736,-.331264,.5],
                             [.5,-.418688,-.081312]],dtype=torch.float32)
    matrix,_=basis(spec)
    filters=[]
    for j,(color,k,q) in enumerate(layout(spec)):
        base=matrix[:,j,0,0].reshape(3,8,8)[color]/(q*q)
        filters.append(channels[color,:,None,None]*base)
    return torch.stack(filters)


@torch.no_grad()
def project_training(images,spec):
    # Match the frequency support of the critic's real and generated inputs.
    # Without it the critic can win by looking only for missing frequencies.
    side = 256 if len(spec)==3 else 128
    assert images.dtype==torch.uint8 and images.shape[-2:]==(side,side)
    filt=project_filters(spec).to(images.device)
    matrix=basis(spec)[0].to(images.device)
    for batch in images.split(64):
        a=F.conv2d(batch.float()-128,filt,stride=8).round().clamp(-64,63)
        rgb=rgb_of(a,matrix).mul(127.5).add(127.5).round().clamp(0,255).byte()
        batch.copy_(rgb)
