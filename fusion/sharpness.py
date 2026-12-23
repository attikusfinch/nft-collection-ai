"""Descriptive edge and noise statistics for the evaluation view.

These numbers separate real edges, smoothing and noise. They are not an
opinion score. Always inspect the accompanying images and compare against
teacher statistics from the same set of requests.
"""
import torch
import torch.nn.functional as F


def detail(x):
    # Input: [N,H,W] luma, 0..255. Strong edges use the strongest 10% of
    # Sobel responses, normalized to the step height of a clean edge.
    f = x.unsqueeze(1)
    u = f[:,:,:-2,2:]+2*f[:,:,1:-1,2:]+f[:,:,2:,2:]
    u = (u-f[:,:,:-2,:-2]-2*f[:,:,1:-1,:-2]-f[:,:,2:,:-2])*0.25
    v = f[:,:,2:,:-2]+2*f[:,:,2:,1:-1]+f[:,:,2:,2:]
    v = (v-f[:,:,:-2,:-2]-2*f[:,:,:-2,1:-1]-f[:,:,:-2,2:])*0.25
    mag = (u.square()+v.square()).sqrt()
    top = mag.flatten(1).topk(mag[0].numel()//10,sorted=False).values.mean(1)
    # Anisotropy of the local structure tensor, weighted by edge energy.
    xx,yy,xy = F.avg_pool2d(torch.cat((u.square(),v.square(),u*v),1),5,2).unbind(1)
    coherence = ((xx-yy).square()+4*xy.square()).sqrt().sum((1,2))/(xx+yy).sum((1,2)).clamp_min(1e-5)
    # Average high-pass residual in the least variable quarter of 8x8
    # patches, located on a 2x smoothed image. White noise is scaled to
    # approximately its standard deviation. Natural textures also contribute.
    coarse = F.avg_pool2d(f,2)
    mean = F.avg_pool2d(coarse,4)
    variance = (F.avg_pool2d(coarse.square(),4)-mean.square()).flatten(1)
    index = variance.topk(variance.size(1)//4,largest=False,sorted=False).indices
    h = f[:,:,:,2:] + f[:,:,:,:-2] - 2*f[:,:,:,1:-1]
    hh = h[:,:,2:] + h[:,:,:-2] - 2*h[:,:,1:-1]
    hh = F.avg_pool2d(hh.abs(),6,8).flatten(1)
    noise = hh.gather(1,index).mean(1)*(1.2533141373/6)
    return torch.stack((top,coherence,noise),1)


def edge_width(luma):
    """Estimate the width of isolated, high-contrast transitions in pixels.

    Look along rows and columns. Nine consecutive pixel differences must
    have at least 50 levels of net contrast and be at least 90% monotone.
    Accept one local maximum per plateau. The total change divided by
    the maximum slope equals 1 for an abrupt step and w for a linear ramp
    spanning w pixels. Multiple textures and noisy edges are excluded.
    Returns per-image sums and counts, including zeros for empty images.
    """
    assert luma.ndim==3 and min(luma.shape[-2:])>=11
    def axis(x):
        slope=x.diff(dim=2).abs()
        jump=(x[:,:,9:]-x[:,:,:-9]).abs()
        change=F.avg_pool2d(slope[:,None],(1,9),stride=1)[:,0]*9
        peak=F.max_pool2d(slope[:,None],(1,9),stride=1)[:,0]
        selected=((jump>=50)&(jump>=.9*change)&(peak==slope[:,:,4:-4])&
                  (peak>slope[:,:,3:-5]))
        value=change/peak.clamp_min(1e-6)
        return (value*selected).sum((1,2)),selected.sum((1,2))
    a,n=axis(luma)
    b,m=axis(luma.transpose(1,2))
    return a+b,n+m
