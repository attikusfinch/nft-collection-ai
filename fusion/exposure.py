"""Diagnostics and an optional training objective for washed-out coats.

Take measurements around the predicted eyes on a 128px evaluation canvas.
None of these diagnostics are filters on the generator output. The ring
test is a proxy for contrast separation, not a detector of eyewear.
"""
import math
import torch
import torch.nn.functional as F


def luminance(x):
    return .299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]


def face(x, eyes):
    # A small grid in eye-aligned coordinates, scaled by the distance
    # between the two eyes. Bound estimates when the locator is uncertain.
    shift = eyes[:,1]-eyes[:,0]
    length = shift.norm(dim=1,keepdim=True).clamp(20,40)
    span = F.normalize(shift,dim=1)*length
    perp = torch.stack((-span[:,1],span[:,0]),1)
    c = eyes.mean(1)[:,None,None]
    u = torch.linspace(-.72,.72,44,device=x.device)
    v = torch.linspace(-.52,.60,34,device=x.device)
    grid = c + u[None,None,:,None]*span[:,None,None] + v[None,:,None,None]*perp[:,None,None]
    # Use true pixel values for endpoint fractions. Do not blur out
    # saturated whites by interpolating in the crop.
    return F.grid_sample(x,(grid+.5)/64-1,mode="nearest",padding_mode="border",align_corners=False)


def ring_contrast(x, eyes):
    """Along rays from each pupil, measure a bright strip between two
    dark regions at the expected scales of a pupil and a spectacle frame.
    Measure the weaker eye, on images with and without glasses.
    """
    theta = torch.arange(32,device=x.device)*(2*math.pi/32)
    radii = torch.arange(26,device=x.device)*.02
    rays = torch.stack([theta.cos(),theta.sin()],1)[:,None]*radii[None,:,None]
    unit = (eyes[:,1]-eyes[:,0]).norm(dim=1).clamp(20,40)
    grid = eyes[:,:,None,None]+unit[:,None,None,None,None]*rays
    y = F.grid_sample(x,(grid.flatten(1,2)+.5)/64-1,align_corners=False,padding_mode="border")
    y = y.reshape(-1,2,len(theta),len(radii))
    inside = y[:,:,:,:7].amin(3)
    gap = y[:,:,:,7:16].amax(3)
    outer = y[:,:,:,16:].amin(3)
    return (gap-torch.maximum(inside,outer)).clamp_min(0).mean(2).amin(1)


def measurements(x,eyes):
    assert x.shape[-2:]==(128,128)
    y = luminance(x)
    crop = face(y,eyes).flatten(1)
    return dict(highlightFraction=(crop>=250).float().mean(1),
                shadowFraction=(crop<=5).float().mean(1),
                rimContrast=ring_contrast(y,eyes))


def subsets(values, y, stats):
    out = {}
    for name,mask in (("white",y[:,0]==0),("black",y[:,0]==1),
                      ("glasses",y[:,1]==2),("bare",y[:,1]==0)):
        if mask.any():
            out[name]=dict(count=int(mask.sum()),**{k:stats(values[k][mask]) for k in
                    ("highlightFraction","shadowFraction","rimContrast","weakerEyeGradient","reflectionError")})
    return out


def exposure_loss(generated, real, pred, gt):
    """Match bright and dark tails in tracked face regions and full frames.

    Average over two independent draws per description and over the
    distributions of the batch. No per-pixel alignment is required.
    """
    def histogram(x):
        p = F.relu(x-.82)
        q = F.relu(-x-.82)
        r = F.relu(x-.955)
        s = F.relu(-x-.955)
        return torch.cat((p,q,3*r,3*s),1).flatten(2).mean(2)*6

    def loss(x):
        a,b,u,v = x.chunk(4)
        grouped = F.smooth_l1_loss(a+b,u+v,beta=.08)
        f,g = x.chunk(2)
        ordered = F.l1_loss(f.sort(0).values,g.sort(0).values)
        return .55*grouped+.45*ordered

    with torch.autocast(device_type=real.device.type, enabled=False):
        x=torch.cat((generated,real)).float()
        xy=torch.cat((pred,gt)).float()
        crop=face(luminance(x),xy)
        return loss(histogram(crop))+.40*loss(histogram(x))
