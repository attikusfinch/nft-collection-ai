"""CPU-only dry runs for new layer layouts. Produces no release candidates."""
import argparse
from dataclasses import asdict

import torch

from data import samples
from network import Generator, Shape, NOISE_ZERO, NOISE_SCALE
from quantize import calibrate, Packed
from train import Sparsity
from vocabulary import CACHE


@torch.inference_mode()
def probe(name, shape, masks):
    import json
    torch.manual_seed(334)
    torch.set_num_threads(4)
    root = CACHE / ("shape-"+name)
    root.mkdir(parents=True, exist_ok=True)
    model=Generator(shape)
    for layer in model.layers:
        if getattr(layer,"branches",1)>1:
            # Probe real routing and different gas traces, not identical
            # replicas of the same initialization.
            torch.nn.init.kaiming_normal_(layer.mix.weight)
    sparse=Sparsity(model, masks, 1, 2)
    sparse.update(2)
    assert shape.size in (128,256)
    means=calibrate(model, "cpu", batches=6, n=32)
    integer=Packed(model, means)
    dest=root/"model.bin"
    meta=integer.export(dest)
    meta.update(experimental=True, shape=asdict(shape), masks=masks)
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    z,y=samples(shape.z,"cpu",views=True,extra=True)
    z=(z*NOISE_SCALE+NOISE_ZERO).round()
    rgb=integer.raw(z,y).byte().permute(0,2,3,1).contiguous()
    dest.with_suffix(".fixture.dct" if shape.spectrum else ".fixture.rgb").write_bytes(rgb.numpy().tobytes())
    dest.with_suffix(".fixture.json").write_text(json.dumps({"noise": z.long().tolist(),"y":y.tolist()}))
    print(name,shape,meta["sha256"],meta["bytes"],model.cost(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--channels",type=int,nargs=4,default=[96,56,44,24])
    ap.add_argument("--sparsity",type=float,nargs="+",default=[.62,.65,.68,.52])
    ap.add_argument("--spectrum",type=int,nargs="+")
    ap.add_argument("--z",type=int,default=12)
    ap.add_argument("--middle",type=int,default=0)
    ap.add_argument("--shift",type=int,default=8)
    ap.add_argument("--routes",type=int,nargs=3)
    ap.add_argument("--fine",action="store_true")
    ap.add_argument("--fine-words",type=int,nargs="+")
    ap.add_argument("--coupled",action="store_true")
    args=ap.parse_args()
    shape=Shape(z=args.z,channels=tuple(args.channels),views=True,extra=True,deep=True,shift=args.shift,
                middle=args.middle,routes=tuple(args.routes or ()),wide=not args.spectrum,spectrum=tuple(args.spectrum or ()),
                coupled=args.coupled,fine=args.fine or bool(args.fine_words),fine_words=tuple(args.fine_words or ()))
    probe(args.name,shape,args.sparsity)
