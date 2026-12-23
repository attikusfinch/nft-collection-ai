"""Initialize a trainable native 256px JPEG head from a 128px generator.

A least-squares change of output basis gives an initial approximation to
the parent. The input to the fit is the *hidden* grid, not an image at
inference time. No teacher frames are read by the initialization. Native
training and pruning of the resulting network happen in refine.py.
"""
import argparse
from dataclasses import asdict,replace
from hashlib import sha256
import torch
from torch.nn import functional as F

from data import training_labels,samples,panel
from network import Generator, shifted, noise_lut, NOISE_ZERO, NOISE_SCALE, load_generator, conditioned
from spectral import project_filters
from train import save_atomic
from vocabulary import CACHE


@torch.no_grad()
def widen_features(source, target, sparsity, shift):
    """Preserve each inherited feature in the same spatial direction.

    Add independent sparse filters and word channels to the last hidden
    layer only. Use their actual responses in the following least-squares
    projection. There are no new inputs to the generator.
    """
    d,n = source.n,target.n
    assert 0<d<n and source.branches==target.branches==1
    assert source.up and target.up and source.d==target.d
    a,b = d//shift,n//shift
    assert 0<a<=b and d-4*a<=n-4*b
    existing = [i*b+j for i in range(4) for j in range(a)]
    existing += [4*b+j for j in range(d-4*a)]
    kept = torch.tensor(existing,device=source.mix.weight.device)
    index = (kept[:,None]*4+torch.arange(4,device=kept.device)).flatten()
    # Inherited connections are already sparse. New filters get the same
    # fan-in budget before calibration, with an independent random support.
    w = target.mix.weight.flatten(1)
    nearest = w.abs().topk(int(w.size(1)*sparsity),largest=False).indices
    w.scatter_(1,nearest,0.)
    w.mul_(source.mix.weight.norm()/w.norm()*(n/d)**.5)
    target.mix.weight.index_copy_(0,index,source.mix.weight)
    if source.factors is not None:
        target.factors.grid.index_copy_(1,kept,source.factors.grid)
    for key in ("weight","bias","running_mean","running_var"):
        getattr(target.bn,key).index_copy_(0,kept,getattr(source.bn,key))
    target.bn.num_batches_tracked.copy_(source.bn.num_batches_tracked)
    return kept


@torch.no_grad()
def initialize_head(parent, spec, batches=24, batch_size=32, sharpening=0., width=0, sparsity=None):
    src = parent.shape
    assert src.coupled and src.wide and src.size==128 and src.extra
    assert spec[2]==256 and batches>0
    device = next(parent.parameters()).device
    width = width or src.channels[-1]
    assert src.channels[-1]<=width<=60 and width%4==0
    channels = (*src.channels[:-1],width)
    high = Generator(replace(src,wide=False,coupled=False,spectrum=tuple(spec),channels=channels)).to(device).eval()
    high.stem.load_state_dict(parent.stem.state_dict())
    for layer,old in zip(high.layers[:-2],parent.layers[:-2]):
        layer.load_state_dict(old.state_dict())
    wider = width>src.channels[-1]
    if wider:
        assert sparsity is not None and not src.routes
        inherited = widen_features(parent.layers[-2],high.layers[-2],sparsity,src.shift)
    else:
        high.layers[-2].load_state_dict(parent.layers[-2].state_dict())
    last = high.layers[-1]
    filt = project_filters(spec).to(device)
    d = last.d
    xx = torch.zeros(d+1,d+1,dtype=torch.float64,device=device)
    xt = torch.zeros(d+1,last.n,dtype=torch.float64,device=device)
    table = (noise_lut().float().to(device)-NOISE_ZERO)/NOISE_SCALE
    labels = training_labels(src.views,device,src.extra)
    for _ in range(batches):
        z = table[torch.randint(256,(batch_size,src.z),device=device)]
        y = labels[torch.randint(len(labels),(batch_size,),device=device)]
        y = conditioned(y,z,src.view_codes)
        a = parent.stem(z,y)
        for layer in parent.layers[:-2]:
            a = layer(a,y)
        features = high.layers[-2](a,y)
        a = features.index_select(1,inherited) if wider else features
        # Approximate the previous decoded output over complete frames. No
        # isolated-tile interpolation, so samples straddling a block edge
        # are included with their actual neighbouring features.
        rgb = F.interpolate(parent.layers[-1](a,y).float(),size=256,mode="bicubic",align_corners=False)
        if sharpening:
            rgb = rgb + sharpening*(rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False))
        target = F.conv2d(rgb.clamp(-1,1)*127.5-.5,filt,stride=8)
        target = target.clamp(-64,63)/last.gain[None,:,None,None]
        t = target.permute(0,2,3,1).reshape(-1,last.n)
        x = shifted(features,last.shift).permute(0,2,3,1).reshape(-1,d)
        x = F.pad(x,(0,1),value=1.)
        xx += x.T @ x
        xt += x.T @ t
    rho = .00004 * xx.trace()/(d+1)
    w = torch.linalg.solve(xx+rho*torch.eye(d+1,device=device),xt).float()
    assert torch.isfinite(w).all()
    last.mix.weight.copy_(w[:-1].T[:,:,None,None])
    last.mix.bias.copy_(w[-1])
    return high


@torch.no_grad()
def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = CACHE/args.source
    folder = CACHE/args.name
    folder.mkdir(exist_ok=True,parents=True)
    parent,state = load_generator(src,args.device)
    spec = (*args.bands,256)
    high = initialize_head(parent,spec,args.batches,args.batch,args.sharpening,args.width,state["args"]["sparsity"][2])
    z,y = samples(parent.shape.z,args.device,views=True,extra=True)
    ref = parent(z,y)
    x = high(z,y)
    assert x.shape==(len(y),3,256,256)
    rgb = F.interpolate(x,size=128,mode="bicubic",antialias=True).clamp(-1,1)
    preview = torch.stack([ref,rgb],1).flatten(0,1)
    panel(preview,8,folder/"initial-pairs.png")
    panel(x[:16],4,folder/"initial-native.png")
    error = float((rgb-ref).abs().mean()*127.5)
    assert error < 18.,error
    cfg = {**state["args"],"promote":vars(args)}
    info = dict(step=0,args=cfg,shape=asdict(high.shape),generator=high.state_dict(),
                digest=state["digest"],samples=state["samples"],eyeAnnotations=state["eyeAnnotations"],
                parent=dict(source=sha256(src.read_bytes()).hexdigest(),step=state["step"],
                            refinement=state.get("refinement"),initialMAE=error))
    save_atomic(info,folder/"initial.pt")
    print(args.name,"native JPEG initialization",spec,"MAE at 128",round(error,5),high.cost(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--bands",nargs=2,type=int,default=(28,6))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=4792)
    p.add_argument("--batches",type=int,default=24)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--sharpening",type=float,default=0.)
    p.add_argument("--width",type=int,default=0,help="Extra capacity in the last feature map, 0 keeps the parent width")
    run(p.parse_args())
