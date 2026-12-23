"""Sliced Wasserstein distance on local structures, used only in training.

A blurred edge and added noise can have the right mean gradient. Compare
the *distributions* of signed responses of 5x5 zero-mean filters at two
resolutions. Every draw uses new projections. A stride coprime to eight
samples every relative position of the pixel shuffle / JPEG grid.
"""
import torch
from torch.nn import functional as F


def local_distance(fake, real):
    with torch.autocast(device_type=real.device.type,enabled=False):
        x = torch.cat((fake,real)).float()
        y = x[:,0:1]*0.299 + x[:,1:2]*0.587 + x[:,2:3]*0.114
        x = torch.cat((y,x[:,0:1]-y,x[:,2:3]-y),dim=1)
        def score(inputs):
            # Equal weights for luma and the two chroma planes combined.
            vectors = torch.randn((24,1,5,5),device=inputs.device)
            vectors = vectors-vectors.mean((2,3),keepdim=True)
            vectors = F.normalize(vectors.flatten(1),dim=1).view(-1,1,5,5)
            values = F.conv2d(inputs,vectors,stride=3,groups=3)
            def project(t):
                return t.transpose(0,1).flatten(1).sort(1).values
            a,b = (project(t) for t in values.chunk(2))
            norm = b.abs().mean(1).clamp_min(0.035)
            shift = (a-b).abs().mean(1)/norm
            return 0.5*(shift[:8].mean()+shift[8:].mean())
        return 0.67*score(x) + 0.33*score(F.avg_pool2d(x,2))


@torch.no_grad()
def center_faces(images, labels, poses, locator, strength):
    # Apply a small integer translation to teacher frames only. Keep
    # individual pose and eye separation, using no interpolation, pixel
    # averaging or texture synthesis. No pixel is sampled from another cat.
    assert 0 < strength <= 1 and images.size(-1)==128
    key = 4*labels[:,1]+poses
    if labels.size(1)>3:
        key = key*12+labels[:,3]*3+labels[:,4]
    coords = []
    for x in images.split(64):
        xy,conf = locator.locate(x.float()/127.5-1)
        coords.append(torch.cat((xy.mean(1),conf.amin(1,keepdim=True),xy[:,1,:1]-xy[:,0,:1]),1))
    obs = torch.cat(coords)
    good = (obs[:,2]>0.7)&(obs[:,3]>14)&(obs[:,3]<48)
    # Group by attire, style and view, never by prompt or image number.
    ids,counts = torch.unique(key,return_counts=True)
    assert int(counts.min())>=8
    anchor = torch.zeros((int(ids.max())+1,3),device=images.device)
    sums = torch.cat((obs[:,:2],torch.ones_like(obs[:,:1])),1)
    anchor.index_add_(0,key,sums*good[:,None])
    targets = (anchor[:,:2]/anchor[:,2:].clamp_min(1))[key]
    move = ((targets-obs[:,:2])*strength).round().long().clamp(-10,10)
    move = torch.where(good[:,None],move,0)
    axis = torch.arange(128,device=images.device)
    def reflect(c):
        # Reflect across the first and last pixel centers.
        return torch.where(c<0,-c,torch.where(c>127,254-c,c))
    for x,step in zip(images.split(64),move.split(64)):
        row = reflect(axis[None,:,None]-step[:,1,None,None])
        col = reflect(axis[None,None,:]-step[:,0,None,None])
        i = torch.arange(len(x),device=images.device)[:,None,None]
        x.copy_(x.permute(0,2,3,1)[i,row,col].permute(0,3,1,2))
    return {"shifted":int(move.any(1).sum()),"meanPixels":round(float(move.abs().float().mean()),4),
            "unmovedUncertain":int((~good).sum())}
