"""Byte word grids. Test optimal rounding, packing bounds and export."""
from itertools import product
import torch

from narrow import quantized_delta, compact
from network import WITH_EXTRA
from quantize import bounds, PackedLayer


def optimal():
    # A group of tiny grids, all possible shifts of the rounded codes.
    # A common integer offset can always be transferred to the anchor.
    for step in (1,2,3,5,16,37):
        x = torch.randint(-100,110,(4,8,7)).double()
        codes = quantized_delta(x,step)
        residual = x-codes*step
        loss = (residual-residual.mean(0)).square().sum(0)
        samples = torch.tensor(list(product((0.,1.),repeat=len(x))))[:,:,None,None]
        terms = x - step*((x/step).floor()[None]+samples)
        ref = (terms-terms.mean(1,keepdim=True)).square().sum(1).amin(0)
        torch.testing.assert_close(loss,ref)
        assert (codes.amin(0)==0).all()


def layer(name,route=-1,partial=False,mode=-1):
    d,n,s = 16,18,4
    p = s*s if name=="stem" else WITH_EXTRA[route] if route>=0 else 1
    w = torch.randn(n,p,d)*.18
    b = torch.randn(32,n,s*s)*3
    if partial:
        b[:12] = 0
        b[25:] = 0
    point = PackedLayer(name,w,b,torch.rand(d)*20,s,route=route)
    original,k = point.discrete()[1],point.k.clone()
    row = compact(point,mode)
    assert row and (point.k==k).all()
    if mode==-1:
        assert row["limited"]==0
        step = torch.tensor(point.narrow["units"])[:,None]
    else:
        step = 1<<mode
    w,b,_ = point.discrete()
    lo,hi,*_ = bounds(w,b,route)
    assert (lo>=-32768).all() and (hi<=32767).all()
    count=torch.zeros_like(b[0])
    drift=torch.zeros_like(count)
    for i,(base,packed) in enumerate(zip(original.split(WITH_EXTRA),b.split(WITH_EXTRA))):
        drift+=(base-packed).mean(0)
        if i==row["anchor"]:
            assert ((base-packed)==(base-packed)[0]).all()
            continue
        assert (packed>=0).all() and (packed%step==0).all()
        count+=packed.amax(0)/step
        if mode==-1:
            residual = base-packed
            assert (residual.amax(0)-residual.amin(0)<=step).all()
    assert count.max()<=255
    if mode==-1:
        assert drift.abs().max()<=.501
    raw=bytearray()
    shape, proof = point.write(raw)
    assert len(raw)==n+w.numel()+2*b.numel()
    assert shape["narrow"]==point.narrow
    assert proof["low"]>=-32768 and proof["high"]<32768
    print(name,"route",route,"maximum",int(count.max()),"positions limited",row["limited"])


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(19704)
    optimal()
    for kind,route,part in (("stem",-1,False),("block1",1,True),
                            ("block1",5,False),("block2",-1,True)):
        for mode in (-1,1,6,8):
            layer(kind,route,part,mode)
