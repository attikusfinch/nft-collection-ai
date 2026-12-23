"""Train a compositional conditional generator using only the training split.

Examples
    python fusion/train.py --name pilot --steps 24000 --rounds 36
    python fusion/train.py --name hybrid --steps 30000 --reconstruct 1
The encoder and discriminator are training aids, discarded at export.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as sn

from data import dataset, extended_dataset, panel, samples, batch
from network import Generator, Shape, FACTORS, NOISE_SCALE, NOISE_ZERO, noise_lut, dimensions, offsets
from vocabulary import CACHE


def heads(logits, y):
    parts = logits.split(dimensions(y.size(1) >= 4, y.size(1) == 6), 1)
    return sum(F.cross_entropy(v, y[:, i]) * (0.6 if i == 3 else 1)
               for i, v in enumerate(parts))


def make_cnn(size, spectral):
    layers = []
    c = 3
    for i, channels in enumerate((48, 80, 128, 192, 224)):
        def conv(k, stride, src, tgt):
            net = nn.Conv2d(src, tgt, k, stride, 1)
            return sn(net) if spectral else net
        layers.extend([conv(4, 2, c, channels), nn.LeakyReLU(0.2)])
        if i in (0, 1, 2):
            layers.extend([conv(3, 1, channels, channels), nn.LeakyReLU(0.2)])
        if not spectral:
            layers.append(nn.BatchNorm2d(channels))
        c = channels
        size //= 2
        if size == 4:
            break
    assert size == 4
    return nn.Sequential(*layers), c*16


class Critic(nn.Module):
    def __init__(self, size, views=False, local=False, extra=False):
        super().__init__()
        self.features, d = make_cnn(size, True)
        self.patch = sn(nn.Conv2d(128, 1, 3, 1, 1)) if local else None
        self.project = sn(nn.Linear(d, 256))
        self.label = nn.Embedding(sum(dimensions(views, extra)), 256)
        self.score = sn(nn.Linear(256, 1))
        self.aux = nn.Linear(256, sum(dimensions(views, extra)))
        self.register_buffer("offsets", offsets(views, extra))

    def forward(self, x, y):
        patch = None
        if self.patch is not None:
            for i, layer in enumerate(self.features):
                x = layer(x)
                if i == 11:
                    patch = self.patch(x).flatten(1)
        else:
            x = self.features(x)
        h = x.permute(0, 2, 3, 1).flatten(1)
        h = F.leaky_relu(self.project(h), 0.2)
        cond = self.label(y + self.offsets).sum(1)
        score = self.score(h).flatten() + (cond*h).sum(1) * (1 / 24)
        return score, self.aux(h), h, patch


class Encoder(nn.Module):
    def __init__(self, size, nz, views=False, extra=False):
        super().__init__()
        self.features, d = make_cnn(size, False)
        self.stats = nn.Linear(d, 2*nz)
        self.y = nn.Embedding(sum(dimensions(views, extra)), 2*nz)
        nn.init.zeros_(self.y.weight)
        self.register_buffer("offsets", offsets(views, extra))

    def forward(self, x, y):
        h = self.features(x).permute(0, 2, 3, 1).flatten(1)
        params = self.stats(h) + self.y(y + self.offsets).sum(1)
        mean, log_std = params.float().chunk(2, 1)
        log_std = log_std.clamp(-3, 1.5)
        kl = 0.5 * (mean.square() + (2*log_std).exp() - 2*log_std - 1)
        z = (mean + log_std.exp() * torch.randn_like(mean)).clamp(-32/12, 31/12)
        return z + ((z * NOISE_SCALE).round() / NOISE_SCALE - z).detach(), kl.mean()


def augment(x, amount):
    if not amount:
        return x
    # Bilinear subpixel jitter, zoom and illumination, shared across domains.
    n, _, h, w = x.shape
    r = (torch.rand(n, 1, 1, 5, device=x.device) - 0.5) * amount
    base = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) * (2 / w) - 1
    yy, xx = torch.meshgrid(base, base, indexing="ij")
    p = torch.stack((xx, yy), -1) * (1 + 0.25*r[..., 2:3]) + r[..., :2]*0.24
    x = F.grid_sample(x.float(), p, padding_mode="reflection", align_corners=False)
    return ((x + r[..., 3:4]*0.2) * (1 + r[..., 4:]*0.16)).contiguous(
        memory_format=torch.channels_last)


def variation(prior, real):
    # Two different latents, identical words. Encourage shape differences,
    # not pixel noise. The second term is a two-draw energy score across
    # coarse luminance and color patches against an independent real image.
    a, b = F.avg_pool2d(prior.float(), 4).chunk(2)
    target = F.avg_pool2d(real[:len(a)], 4)
    distance = (a-b).abs().mean((1, 2, 3))
    coverage = F.relu(0.18-distance).mean()
    energy = (a-target).abs().mean() + (b-target).abs().mean() - distance.mean()
    return coverage + 0.35*energy, distance.mean()


def layout_variation(prior):
    # The global energy score alone can be satisfied by changing the
    # background. Compare the central silhouette and eyes at low resolution,
    # using local contrast and gradients which are invariant to global tint.
    if prior.size(2)==128:
        prior=F.avg_pool2d(prior,2)
    crop = prior[:, :, 12:52, 12:52].float()
    p = F.avg_pool2d(crop,4,2)
    a,b = p.chunk(2)
    color = (a-b).abs().mean((1,2,3))
    lum = p[:,0]*0.299+p[:,1]*0.587+p[:,2]*0.114
    x = lum[:,1:-1,2:]-lum[:,1:-1,:-2]
    y = lum[:,2:,1:-1]-lum[:,:-2,1:-1]
    left,right = torch.stack((x,y),1).flatten(1).chunk(2)
    geometry = 1-F.cosine_similarity(left,right,dim=1)
    return F.relu(0.205-color).mean()+0.45*F.relu(0.30-geometry).mean()


def texture_loss(samples, images):
    # Match the energy at short scales and avoid a periodic grid from
    # subpixel convolutions. Compare edges in both axes and along diagonals.
    def moments(t):
        f = t.float()
        a = f[:, :, : -1, :-1]
        v = (a-f[:, :, 1:, :-1]).abs()
        h = (a-f[:, :, :-1, 1:]).abs()
        corner = (a + f[:, :, 1:, 1:] - f[:, :, 1:, :-1] - f[:, :, :-1, 1:]).abs()
        return torch.cat([u.mean((2, 3)) for u in (v, h, corner)], 1)
    return F.l1_loss(moments(samples), moments(images))


def seams(samples, images, period=8):
    # Match the teacher's actual energy at tile boundaries, including the
    # immediately adjacent columns. Penalizing *every* edge blurs eyes.
    def energy(t):
        t=t.float()
        def one(x):
            delta=(x[...,1:]-x[...,:-1]).abs()
            edge=delta[...,period-1::period]
            left=delta[...,period-2:-1:period]
            right=delta[...,period::period]
            n=edge.size(-1)
            return (edge-0.5*(left[...,:n]+right[...,:n])).mean((2,3))
        return torch.cat((one(t),one(t.transpose(2,3))),1)
    return F.l1_loss(energy(samples),energy(images))


class Sparsity:
    """Gradually remove the least important connections in each filter."""
    def __init__(self, g, rates, start, stop):
        self.weights = [l.mix.weight for l in g.layers]
        assert len(rates) == len(self.weights)
        assert 0 < start < stop and all(0 <= t < 1 for t in rates)
        self.start = start
        self.stop = stop
        self.rates = rates
        self.masks = []

    @torch.no_grad()
    def update(self, step):
        if step < self.start:
            return
        if not self.masks or (step <= self.stop and (step % 100 == 0 or step == self.stop)):
            f = 1 - max(0, (self.stop-step)/(self.stop-self.start))**2
            self.masks = []
            for w, rate in zip(self.weights, self.rates):
                k = int(w.size(1)*rate*f)
                remove = w.abs().flatten(1).topk(k, largest=False).indices
                mask = torch.ones_like(w).flatten(1)
                mask.scatter_(1, remove, 0)
                self.masks.append(mask.reshape_as(w))
        torch._foreach_mul_(self.weights, self.masks)


def initialize(seed, device):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(5)


def save_atomic(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def snapshot(folder, g, step, fixed, info):
    g.eval()
    image = g(*fixed)
    assert torch.isfinite(image).all()
    panel(image, 8, folder / f"seen-{step:06}.png", scale=2)
    save_atomic({"generator": g.state_dict(), "step": step, **info}, folder / f"g-{step:06}.pt")


@torch.no_grad()
def expand_routes(target, source, digest):
    """Clone a trained network into one or more conditional filter banks.

    Each branch starts from the same generator. Newly enabled input grids
    are zero. At this point there is no change to the mathematical mapping.
    """
    state = torch.load(source, map_location="cpu", weights_only=True)
    old = Shape(**state["shape"])
    new = target.shape
    assert state["digest"] == digest and not old.routes
    for k, v in asdict(old).items():
        if k not in ("routes", "fine", "fine_words"):
            assert v == getattr(new, k), k
    assert new.fine or not old.fine
    base = Generator(old)
    base.load_state_dict(state.get("ema", state["generator"]))
    out = base.state_dict()
    for i, layer in enumerate(target.layers):
        prefix = f"layers.{i}."
        if getattr(layer, "branches", 1) > 1:
            key = prefix + "mix.weight"
            out[key] = out[key].repeat(layer.branches, 1, 1, 1)
        if layer.factors is None:
            continue
        src = base.layers[i].factors
        key = prefix + "factors.grid"
        out[key] = src.effective() if src is not None else torch.zeros_like(layer.factors.grid)
        if layer.factors.active is not None:
            assert not (out[key].cpu() * (1-layer.factors.active.cpu())).any()
    target.load_state_dict(out, strict=True)
    return dict(model=sha256(source.read_bytes()).hexdigest(), step=state["step"],
                training=state["args"], shape=asdict(old))


def train(args):
    device = args.device
    initialize(args.seed, device)
    shape = Shape(z=args.z, channels=tuple(args.channels), second=not args.single,
                  shift=args.shift, middle=args.middle, low=args.low, views=args.views or args.extra, deep=args.deep, extra=args.extra,
                  spectrum=tuple(args.spectrum or ()), wide=args.wide or args.coupled, coupled=args.coupled, fine=args.fine or bool(args.fine_words),
                  fine_words=tuple(args.fine_words or ()), routes=tuple(args.routes or ()))
    assert len(shape.channels) >= 3
    assert args.rounds <= 36, "Keep four additional training-pair rounds for validation"
    root = CACHE / args.name
    root.mkdir(exist_ok=True, parents=True)
    loader = extended_dataset if shape.extra else dataset
    data = loader(args.rounds, device=device, size=shape.size)
    alignment = align_digest = None
    if args.align:
        from landmarks import load_locator
        from patches import center_faces
        aligner = load_locator(device,CACHE/(args.locator+".pt"))
        alignment = center_faces(*data[:3],aligner,args.align)
        align_digest = aligner.digest
        print("training alignment",alignment,flush=True)
        del aligner
    if args.contours or args.seed_distance:
        from contours import contour_loss, pair_distance
        assert not args.seed_distance or args.pairs
    if args.patch_distance:
        from patches import local_distance
    if shape.spectrum:
        from spectral import project_training
        project_training(data[0], shape.spectrum)
    if shape.coupled:
        from coupled import project_training
        project_training(data[0])
    print("samples", len(data[0]), data[-1], "shape", shape, flush=True)
    def prepare(model):
        return model.to(device, memory_format=torch.channels_last)
    g = prepare(Generator(shape))
    if args.smooth_init:
        # ICNR-style initialization: give neighboring subpixels a common
        # starting convolution while retaining small independent updates.
        with torch.no_grad():
            for layer in g.layers:
                if shape.coupled and layer.last:
                    layer.smooth()
                elif layer.up:
                    w = layer.mix.weight.view(-1, layer.growth**2, layer.d)
                    w.copy_(w[:, :1].clone() * 0.96 + w * 0.04)
    if args.smooth_grid:
        # Independent full-strength noise at 16/32 px creates a persistent
        # lattice. Start each fine word grid as a smooth residual instead.
        # This changes initialization only. All active sites stay trainable.
        with torch.no_grad():
            for layer in g.layers:
                if layer.factors is None:
                    continue
                t = layer.factors.grid
                soft = F.avg_pool2d(t,3,stride=1,padding=1,count_include_pad=False)
                t.copy_(soft*min(1.7,14/t.size(-1))+t*0.04)
    parent = None
    if args.adapt and not args.resume:
        parent = expand_routes(g, CACHE / args.adapt, data[-1])
        print("initialized from", parent["model"], "at", parent["step"], flush=True)
    if args.small_critic or args.focus or args.lattice or args.edges:
        from detail import DetailCritic, scale64, lattice, local_edges
        assert shape.size == 128
    global_size = 64 if args.small_critic else shape.size
    def global_input(t):
        return scale64(t) if args.small_critic else t
    d = prepare(Critic(global_size, shape.views, args.patch > 0, shape.extra))
    e = prepare(Encoder(global_size, shape.z, shape.views, shape.extra)) if args.reconstruct else None
    sparsity = (Sparsity(g, args.sparsity, args.sparse_start, args.sparse_stop)
                if args.sparsity else None)
    ema = deepcopy(g).eval().requires_grad_(False)
    print("inference workload", g.cost(), flush=True)
    perceptual = None
    if args.perceptual:
        from perception import ImageFeatures
        assert e is not None
        perceptual = prepare(ImageFeatures()).eval()
    focus = paired = pairs = None
    dpars = list(d.parameters())
    locator = eye = spectral_loss = None
    if args.eyes:
        from landmarks import load_locator
        from eye_loss import EyeCritic, eye_inputs
        assert shape.size == 128 and e is not None
        locator = load_locator(device, CACHE / (args.locator+".pt"))
        eye = prepare(EyeCritic())
        dpars += list(eye.parameters())
        print("eye annotations",locator.digest,flush=True)
    if args.power:
        from power import SpectrumLoss
        spectral_loss = SpectrumLoss(shape.size).to(device)
    if args.focus:
        focus = prepare(DetailCritic())
        dpars += list(focus.parameters())
    if args.pairs:
        from pairs import partners, draw_pairs, PairCritic
        assert args.pairs > 0 and args.variation and shape.views
        pairs = partners(data)
        paired = prepare(PairCritic())
        dpars += list(paired.parameters())
    gpars = list(g.parameters())
    opt = torch.optim.Adam(gpars + (list(e.parameters()) if e else []),
                           lr=args.glr, betas=(0.0, 0.99), fused=device == "cuda")
    disc = torch.optim.Adam(dpars, lr=args.dlr, betas=(0.0, 0.99), fused=device == "cuda")
    info = {"shape": asdict(shape), "samples": len(data[0]), "digest": data[-1], "args": vars(args)}
    if parent:
        info["parent"] = parent
    if locator is not None or align_digest is not None:
        info["eyeAnnotations"] = locator.digest if locator is not None else align_digest
    if alignment:
        info["alignment"] = alignment
    fixed = samples(shape.z, device, views=shape.views, extra=shape.extra)
    lut = (noise_lut().float().to(device) - NOISE_ZERO) / NOISE_SCALE
    start = 0
    state_path = root / "training.pt"
    if args.resume:
        state = torch.load(state_path, map_location=device, weights_only=True)
        assert Shape(**state["shape"]) == shape
        if "parent" in state:
            info["parent"] = state["parent"]
        for k in ("samples", "digest", "eyeAnnotations"):
            assert state.get(k) == info.get(k)
        for key, module in (("generator", g), ("ema", ema), ("critic", d), ("encoder", e),
                            ("paired", paired), ("focus", focus), ("eyes", eye), ("opt", opt), ("disc", disc)):
            if module is not None:
                module.load_state_dict(state[key])
        start = state["step"]
        torch.random.set_rng_state(state["cpu_rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["rng"].cpu())
        del state
    elif state_path.exists():
        raise FileExistsError(f"{state_path} exists. Use --resume or a new name.")
    if sparsity and start:
        sparsity.update(start)
    t0 = time.monotonic()
    if args.structure:
        assert args.variation>0
    bs = args.batch
    assert bs % 2 == 0
    stats = torch.zeros(8, device=device)
    accum = 0
    for step in range(start+1, args.steps+1):
        if paired is not None:
            real, y = draw_pairs(data, pairs, bs)
        else:
            real, y = batch(data, bs, device, views=shape.views)
        z = lut[torch.randint(256, (bs, shape.z), device=device)]
        kl = rec = dist = z.new_zeros(())
        prior_y = y[:bs//2].repeat(2, 1) if args.variation else y
        jitter = 0.0 if args.crisp and step % args.crisp == 0 else args.jitter
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.amp):
            if e is not None:
                enc, kl = e(global_input(real), y)
                prior, recon = g(torch.cat((z, enc)), torch.cat((prior_y, y))).chunk(2)
                rec = F.l1_loss(recon, real)
                rec = rec + F.l1_loss(F.avg_pool2d(recon, 4), F.avg_pool2d(real, 4)) * 0.4
                # The critic sees prior samples and a random half of the reconstructions.
                fake = torch.cat((prior, recon[:bs//2]))
                fy = torch.cat((prior_y, y[:bs//2]))
            else:
                prior = fake = g(z, prior_y)
                fy = prior_y
            d.requires_grad_(True)
            outs, aux, feat, patch = d(augment(global_input(torch.cat((real, fake.detach()))), jitter),
                                torch.cat((y, fy)))
            pos, neg = outs[:bs], outs[bs:]
            dl = F.relu(1-pos).mean() + F.relu(1+neg).mean() + args.dclass*heads(aux[:bs], y)
            if patch is not None:
                dl = dl + args.patch * (F.relu(1-patch[:bs]).mean() + F.relu(1+patch[bs:]).mean())
            if focus is not None:
                focus.requires_grad_(True)
                dl = dl + focus.loss(prior, real)
            if eye is not None:
                eye.requires_grad_(True)
                eye_real, eye_prior, eye_rec = eye_inputs(locator,prior,real,recon)
                dl = dl + eye.loss(eye_real,eye_prior)
            if paired is not None:
                paired.requires_grad_(True)
                dl = dl + paired.loss(prior, real)
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        d.requires_grad_(False)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.amp):
            scores, cls, ff, patch = d(augment(global_input(fake), jitter), fy)
            gen_cls = heads(cls, fy)
            fm = (ff.mean(0)-feat.detach()[:bs].mean(0)).abs().mean()
            gl = -scores.mean() + args.gclass*gen_cls + args.features*fm
            if patch is not None:
                gl = gl - args.patch * patch.mean()
            if focus is not None:
                focus.requires_grad_(False)
                strength = min(1., step / max(1, args.warmup))
                gl = gl - args.focus * strength * focus(prior).mean()
            if eye is not None:
                eye.requires_grad_(False)
                strength = min(1., step / max(1, args.warmup))
                gl = gl + args.eyes * (args.eye_recon * eye_rec-strength * eye(eye_prior).mean())
            if spectral_loss is not None:
                gl = gl + args.power * spectral_loss(prior,real)
            if args.contours:
                gl = gl + args.contours * contour_loss(prior, real)
            if args.seed_distance:
                gl = gl + args.seed_distance * pair_distance(prior, real)
            if args.patch_distance:
                gl = gl + args.patch_distance * local_distance(prior,real)
            if args.lattice:
                gl = gl + args.lattice * lattice(prior, real, 8)
            if args.edges:
                gl = gl + args.edges * local_edges(prior, real)
            if paired is not None:
                paired.requires_grad_(False)
                gl = gl + args.pairs * paired.penalty(prior)
            if args.texture:
                ref = real[:bs//2].repeat(2, 1, 1, 1) if args.variation else real
                gl = gl + args.texture * texture_loss(prior, ref)
            if args.seams:
                gl = gl + args.seams * seams(prior,real)
            if perceptual is not None:
                gl = gl + args.perceptual * perceptual(recon, real)
            if args.variation:
                penalty, dist = variation(prior, real)
                gl = gl + args.variation*penalty
                if args.structure:
                    gl = gl + args.structure * layout_variation(prior)
            if e is not None:
                taper = max(0, 1-step/args.warmup) if args.warmup else 0
                gl = gl + args.reconstruct * (1 + 3*taper) * (rec + args.kl * kl)
        opt.zero_grad(set_to_none=True)
        gl.backward()
        torch.nn.utils.clip_grad_norm_(gpars, 15.)
        opt.step()
        if sparsity:
            sparsity.update(step)
        with torch.no_grad():
            fraction = max(args.ema, 2 / (step+1))
            torch._foreach_lerp_(list(ema.parameters()), gpars, fraction)
            # Track BN means with the parameters. Recalibrate before export.
            bufs = [(a, b) for a, b in zip(ema.buffers(), g.buffers()) if a.is_floating_point()]
            torch._foreach_lerp_([a for a, b in bufs], [b for a, b in bufs], fraction)
            stats.add_(torch.stack((dl, gl, pos.mean(), neg.mean(), gen_cls, rec, kl, dist)))
            accum += 1
        if step % args.log == 0 or step in (1, args.steps):
            v = stats / accum
            assert torch.isfinite(v).all(), "training diverged"
            print(f"{step:6d}", "dl gl pos neg cls rec kl div", *(f"{t:.4f}" for t in v.tolist()),
                  f"{(time.monotonic()-t0)/(step-start)*1000:.1f} ms", flush=True)
            stats.zero_()
            accum = 0
        if step % args.every == 0 or step in (500, args.steps):
            snapshot(root, ema, step, fixed, info)
            save_atomic({**info, "step": step, "generator": g.state_dict(), "ema": ema.state_dict(),
                         "critic": d.state_dict(), "encoder": e.state_dict() if e else None,
                         "paired": paired.state_dict() if paired is not None else None,
                         "focus": focus.state_dict() if focus is not None else None,
                         "eyes": eye.state_dict() if eye is not None else None,
                         "opt": opt.state_dict(), "disc": disc.state_dict(),
                         "cpu_rng": torch.random.get_rng_state(),
                         "rng": torch.cuda.get_rng_state() if device == "cuda" else None},
                        state_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=5307)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--log", type=int, default=250)
    parser.add_argument("--every", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--coupled", action="store_true", help="shared 4x brightness and 2x color projection")
    parser.add_argument("--wide", action="store_true", help="4x subpixel RGB output at 128x128")
    parser.add_argument("--spectrum", nargs=2, type=int, metavar=("LUMA","CHROMA"))
    parser.add_argument("--routes", type=int, nargs=3, help="Gate each hidden matrix by a word group, -1 to share it")
    parser.add_argument("--adapt", help="Initialize a training run from a compatible shared generator under tmp/")
    parser.add_argument("--z", type=int, default=24)
    parser.add_argument("--channels", nargs="+", type=int, default=[112, 64, 40, 24])
    parser.add_argument("--middle", type=int, default=0)
    parser.add_argument("--low", type=int, default=4)
    parser.add_argument("--shift", type=int, default=8)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--texture", type=float, default=0)
    parser.add_argument("--perceptual", type=float, default=0)
    parser.add_argument("--small-critic", action="store_true")
    parser.add_argument("--focus", type=float, default=0)
    parser.add_argument("--eyes", type=float, default=0)
    parser.add_argument("--align", type=float, default=0)
    parser.add_argument("--contours", type=float, default=0)
    parser.add_argument("--seed-distance", type=float, default=0)
    parser.add_argument("--patch-distance", type=float, default=0)
    parser.add_argument("--eye-recon", type=float, default=6)
    parser.add_argument("--locator", default="eyes")
    parser.add_argument("--power", type=float, default=0)
    parser.add_argument("--fine-words", type=int, nargs="+", help="word group indices to inject at 32px")
    parser.add_argument("--lattice", type=float, default=0)
    parser.add_argument("--edges", type=float, default=0)
    parser.add_argument("--seams", type=float, default=0)
    parser.add_argument("--fine", action="store_true", help="word input at 32×32")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--sparsity", nargs="+", type=float)
    parser.add_argument("--sparse-start", type=int, default=6000)
    parser.add_argument("--sparse-stop", type=int, default=16000)
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--smooth-init", action="store_true")
    parser.add_argument("--smooth-grid", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--glr", type=float, default=0.0005)
    parser.add_argument("--dlr", type=float, default=0.0002)
    parser.add_argument("--jitter", type=float, default=0.8)
    parser.add_argument("--dclass", type=float, default=0.4)
    parser.add_argument("--gclass", type=float, default=0.6)
    parser.add_argument("--features", type=float, default=2.0)
    parser.add_argument("--patch", type=float, default=0)
    parser.add_argument("--variation", type=float, default=0)
    parser.add_argument("--pairs", type=float, default=0)
    parser.add_argument("--structure", type=float, default=0)
    parser.add_argument("--crisp", type=int, default=0)
    parser.add_argument("--reconstruct", type=float, default=0.0)
    parser.add_argument("--kl", type=float, default=0.035)
    parser.add_argument("--ema", type=float, default=0.006)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
