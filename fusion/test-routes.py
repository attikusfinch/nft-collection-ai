"""Functional checks for conditional filters and native detail losses.

No teacher data is needed. A single packed model is decoded independently
and the SIMD implementation has separate tests in test-kernel.cjs.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from contours import contour_loss, pair_distance
from evaluate import IntegerModel
from network import Generator, Shape, WITH_EXTRA, NOISE_SCALE, NOISE_ZERO, noise_lut
from quantize import Packed, calibrate
from rounding import refine
from train import expand_routes


def run(device):
    torch.manual_seed(37366)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = Shape(z=8, channels=(32, 24, 16, 12), views=True, extra=True,
                 second=True, deep=True, wide=True, coupled=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for old, routes in [(base, (3,1,5)),
                            (replace(base, coupled=False, wide=False, spectrum=(21,10)), (0,2,4))]:
            new = replace(old, fine=True, routes=routes)
            a, b = (Generator(shape).to(device).eval() for shape in (old, new))
            model = root/"parent.pt"
            torch.save(dict(shape=asdict(old), digest="test", step=1, args={}, generator=a.state_dict()),model)
            expand_routes(b,model,"test")
            y = torch.arange(16,device=device)[:,None] % torch.tensor(WITH_EXTRA,device=device)
            z = noise_lut().to(device).float()[torch.randint(256,(len(y),old.z),device=device)]
            x = (z - NOISE_ZERO) / NOISE_SCALE
            with torch.no_grad():
                torch.testing.assert_close(a(x,y),b(x,y),atol=2e-5,rtol=1e-5)
                for block in b.layers[:-1]:
                    block.mix.weight.add_(torch.randn_like(block.mix.weight)*0.012)
            loss = b(x,y).square().mean()
            loss.backward()
            for block in b.layers[:-1]:
                grad = block.mix.weight.grad.reshape(block.branches,-1)
                assert torch.isfinite(grad).all() and grad.abs().sum(1).min()>0
            b.requires_grad_(False)
            net = Packed(b,calibrate(b,device,batches=3,n=32))
            refine(b,net,0.4,batches=2,projection=0.0 if old.coupled else None)
            target = root/"bank.bin"
            meta = net.export(target)
            target.with_suffix(".json").write_text(json.dumps(meta))
            decoded = IntegerModel(target,device)
            with torch.no_grad():
                for noise in (z,z*0,z*0+63):
                    assert torch.equal(net.raw(noise,y).byte(),decoded.raw(noise,y))
            print("All branches and integer inputs OK",routes,meta["sha256"])
    x = F.avg_pool2d(torch.randn(6,3,130,130,device=device),3,1)
    x = x.clamp(-1,1)
    assert contour_loss(x,x)==0 and pair_distance(x,x)==0
    y = F.avg_pool2d(x,5,1,2).requires_grad_(True)
    loss = contour_loss(y,x)+pair_distance(y,x)
    loss.backward()
    assert torch.isfinite(loss) and loss>0
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum()>0
    print("Contour and paired examples OK",device)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    run(parser.parse_args().device)
