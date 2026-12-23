"""Fit only new word columns of the fixed integer Fusion model.

The base matrices, noise, spatial shifts and decoder stay bit-identical.
The only supervision is on separate headwear OR neckwear examples.
"""
import hashlib
import json
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from network import shifted
from vision import Vision
from vocabulary import HERE, CACHE

ROOT = CACHE / "wardrobe"
device = "cuda"


def tensor(x):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def snap(x):
    return x + (x.round() - x).detach()


class Layer:
    def __init__(self, desc, read):
        self.desc = desc
        r, s, d = desc["rows"], desc["side"], desc["input"]
        self.stem = desc["name"] == "stem"
        self.scale = tensor(2.**read("u1", r)).view(1, r, 1, 1)
        self.w = tensor(read("i1", r*s*s if self.stem else r, d))
        if not desc["words"]:
            self.fixed = tensor(read("<u2", r)).view(1,r,1,1)
            return
        base = tensor(read("<u2", 47, r, s, s))
        groups = list(base.split([4,8,8,20,4,3]))
        anchor = desc["narrow"]["anchor"]
        u = tensor(desc["narrow"]["units"]).view(1,r,1,1)
        # Fuse the two illustrated looks once, rounding to the original
        # per-channel unit. This is one embedding, independent of the seed.
        step = u if anchor != 5 else 1
        groups[5] = torch.cat(((groups[5][:2].mean(0,True)/step).round()*step,groups[5][2:]))
        self.groups = groups
        self.initial = torch.cat([groups[1][[5,1,7,5]],groups[4][[3,1,1,3]]])
        self.unit = torch.cat([(u if anchor != i else torch.ones_like(u)).expand(4,-1,-1,-1)
                               for i in (1,4)])
        # Keep the maximum of the summed byte deltas <= 255, even
        # when both new factors are simultaneously selected.
        room = 255*u - sum(g.amax(0,True) for j,g in enumerate(groups) if j != anchor)
        assert room.min() >= 0
        self.hi = torch.cat([(groups[i].amax(0,True)+(room/2/u).floor()*u).expand(4,-1,-1,-1)
                             for i in (1,4)])
        self.delta = torch.zeros_like(self.initial, requires_grad=True)

    def columns(self, baseline=False):
        raw = self.initial if baseline else self.initial + self.delta*self.scale
        val = snap(raw/self.unit)*self.unit
        bounded = torch.minimum(self.hi, val.clamp(min=0))
        val = bounded + .05*((val-bounded)-(val-bounded).detach())
        g = self.groups
        return torch.cat([g[0],g[1],val[:4],g[2],g[3],g[4],val[4:],g[5]])

    def run(self, x, tags, baseline=False):
        s, r = self.desc["side"], self.desc["rows"]
        if self.stem:
            x = F.linear(x,self.w).view(-1,r,s,s)
        else:
            x = F.conv2d(shifted(x,self.desc["shift"]) if self.desc["shift"] else x,self.w[:,:,None,None])
        b = self.columns(baseline)[tags].sum(1) if self.desc["words"] else self.fixed
        v = (x + b - 32768)/self.scale
        val = v+(v.floor()-v).detach()
        x = val.clamp(0,self.desc["levels"])
        if self.desc["shuffle"]:
            x = F.pixel_shuffle(x,self.desc.get("growth",2))
        return x


def load():
    buf = zlib.decompress((HERE/"model.bin").read_bytes())
    assert buf[:4] == b"SCF5"
    pos = 8+int.from_bytes(buf[4:8],"little")
    desc = json.loads(buf[8:pos])
    header = b"SCF6" + buf[4:pos+256]
    lut = tensor(list(buf[pos:pos+256]))
    pos += 256
    blocks = []

    def read(dtype, *shape):
        nonlocal pos
        data = np.frombuffer(buf,dtype, int(np.prod(shape)), pos).copy().reshape(shape)
        pos += data.nbytes
        blocks.append(data.tobytes())
        return data

    layers = [Layer(l,read) for l in desc]
    assert pos == len(buf)
    return layers, lut, header, blocks


def tags(y, z):
    out = y + torch.tensor([0,4,16,24,44,52],device=device)
    out[:,3] += 3*y[:,3]+(z[:,0]>=32).long()+2*(z[:,1]>=32).long()
    return out


def run(layers, y, z, baseline=False):
    ids = tags(y,z)
    x = z
    for layer in layers:
        x = layer.run(x,ids,baseline)
    return x


@torch.no_grad()
def save(layers, lut, header, blocks, step):
    from PIL import Image
    for i,l in enumerate(layers[:-1]):
        b = l.columns()
        assert b.min() >= 0 and b.max() <= 65535
        blocks[3*i+2] = b.cpu().numpy().astype("<u2").tobytes()
    raw = header + b"".join(blocks)
    meta = json.loads((HERE/"model.json").read_text())
    meta = {k:meta[k] for k in ("runtime","policy")}
    meta["runtime"]["combine"] = [2,2,0]
    meta.update(sha256=hashlib.sha256(raw).hexdigest(), steps=step,
                source=json.loads((HERE/"model.json").read_text())["sha256"])
    out = ROOT / f"step-{step}"
    out.mkdir(exist_ok=True)
    (out/"model.bin").write_bytes(zlib.compress(raw,9))
    (out/"model.json").write_text(json.dumps(meta,indent=2)+"\n")
    y = torch.tensor([[i%4,8+j%4,i,i%5,4+(j%4+i//2)%4,j//4]
                      for j in range(8) for i in range(8)],device=device)
    z = lut[torch.randint(256,(len(y),16),generator=torch.Generator().manual_seed(761))]
    x = run(layers,y,z).byte().permute(0,2,3,1).cpu().numpy()
    (out/"model.fixture.json").write_text(json.dumps(dict(y=y.tolist(),noise=z.int().tolist()))+"\n")
    (out/"model.fixture.rgb").write_bytes(x.tobytes())
    Image.fromarray(x.reshape(8,8,128,128,3).transpose(0,2,1,3,4).reshape(1024,1024,3)).save(out/"samples.png")


def train():
    torch.manual_seed(342)
    layers, lut, header, blocks = load()
    data = [np.load(f) for f in sorted(ROOT.glob("part-*.npz"))]
    y = torch.tensor(np.concatenate([a["y"] for a in data]), device=device).long()
    assert len(y) == 768 and ((y[:,1]>=8) ^ (y[:,4]>=4)).all()
    y[:,5] = (y[:,5]==2).long()
    x = tensor(np.concatenate([a["x"] for a in data])).permute(0,3,1,2)/127.5-1
    vision = Vision().to(device)
    params = [l.delta for l in layers[:-1]]
    opt = torch.optim.Adam(params,lr=.24)
    size = 32
    weights = torch.arange(128,device=device)[None,None,:,None]
    mask = torch.where((y[:,1]>=8)[:,None,None,None],weights<53,weights>=90).float()
    for i in range(1,1601):
        ix = torch.randint(len(y),(size,),device=device)
        real, labels = x[ix], y[ix]
        z = lut[torch.randint(256,(size,16),device=device)]
        out = run(layers,labels,z)/127.5-1
        # Compare the reference only in the region of the new feature.
        # Preserve the generated face, geometry and background elsewhere.
        m = mask[ix]
        with torch.no_grad():
            old = run(layers,labels,z,baseline=True)/127.5-1
        grid = vision.frame(size)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            feats = vision(out,grid)
            with torch.no_grad():
                target = vision(real,grid)
        feature = sum((1-F.cosine_similarity(a,b,dim=-1)).mean() for a,b in zip(feats,target))
        protect = ((out-old).abs()*(1-m)).mean()
        color = sum((F.avg_pool2d(out-real,k).abs()*F.avg_pool2d(m.expand_as(out),k)).mean()
                    for k in (4,12))
        reg = sum(p.square().mean() for p in params)
        loss = feature + color*.75 + protect*1.9 + reg*.00015
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (900,1300):
            opt.param_groups[0]["lr"] *= .4
        if i%100==0:
            print(i, [round(t.item(),5) for t in (feature,color,protect,reg)],flush=True)
        if i in (400,900,1600):
            save(layers,lut,header,blocks,i)


if __name__ == "__main__":
    train()
