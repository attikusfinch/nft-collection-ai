"""Distill the diffusion prior into the few-step network that runs in TVM.

The trained thing is exactly the sampler of the contract: noise, T passes of one
denoiser with fresh noise in between, then a decoder that never sees the words.
"""
import argparse, math, sys, time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
from ae import corpus_cached, sheet
from breeds import Critic, Eyes, VALIDATION, similar
from contours import contour_loss
from detail import DetailCritic, lattice, local_edges
from eye_loss import centers, windows
from face_loss import PortraitCritic, portrait_pairs, proportions
from landmarks import load_locator
from layers import Decoder, Encoder, Experts, blend, ratios
from prior import DiT, SCALE, SIZES, chain_noise, sample, view_flip
from train import seams
from distill import Match
from vision import Vision
from vocabulary import CACHE


class Asked(Critic):
    """Also shows real drawings with a wrong request, so that words matter."""

    def loss(self, real, fake, t, rt):
        wrong = rt.clone(); k = torch.randint(6, (len(rt),), device=rt.device)
        size = torch.tensor(SIZES, device=rt.device)[k]; row = torch.arange(len(rt), device=rt.device)
        wrong[row, k] = (rt[row, k]+1+(torch.rand(len(rt), device=rt.device)*(size-1)).long()) % size
        r, f, g = self(real, rt), self([v.detach() for v in fake], t), self(real, wrong)
        return torch.stack([F.relu(1-a).mean()+.7*F.relu(1+b).mean()+.3*F.relu(1+c).mean() for a, b, c in zip(r, f, g)]).mean()


class Sampler(nn.Module):
    def __init__(self, c, a, b, schedule=(16, 32, 48), pre=0, mid=0, flat=0, repeat=0, fine=0, **k):
        super().__init__()
        self.schedule, self.c = tuple(schedule), c
        self.ratios = ratios([0, *schedule])
        self.net = Experts(c, steps=len(schedule)+1, **k)
        self.dec = Decoder(c, a, b, pre=pre, mid=mid, flat=flat, repeat=repeat, fine=fine)

    def noise(self, n):
        return chain_noise((n, self.c, 8, 8), next(self.parameters()).device)

    def latents(self, y, eps=None):
        # The seed fixes the noise once. Every later step only moves along the flow.
        x, out = self.noise(len(y)) if eps is None else eps, []
        for i in range(len(self.schedule)+1):
            t = torch.full((len(y),), i, device=y.device)
            out.append(self.net(x, t, y))
            if i < len(self.schedule):
                x = blend(x, out[-1], self.ratios[i])
        return out

    def forward(self, y, eps=None):
        return self.dec(self.latents(y, eps)[-1])


@torch.no_grad()
def invert(net, u, y, steps=24):
    """Follow the prior from a drawing back to the noise it came from."""
    ts = torch.linspace(0, 1, steps+1, device=u.device)
    ts = 1.5*ts/(1+.5*ts)
    f = lambda x, t: net(x, t.expand(len(x)), y).float()
    x = u
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(steps):
            d = f(x, ts[i]); e = x + (ts[i+1]-ts[i])*d
            x = x + (ts[i+1]-ts[i])*.5*(d + f(e, ts[i+1]))
    return x


def pairs(prior, z, y, path):
    """Noise for every drawing, and new kittens of the prior for fresh noise."""
    if path.exists():
        return {k: v.cuda() for k, v in torch.load(path, weights_only=True).items()}
    q = lambda x: (x*SCALE+32).round().clamp(0, 63).byte()
    inv = torch.stack([torch.cat([q(invert(prior, ((a.float()-32)/SCALE), b)) for a, b in zip(z[f].split(512), y[f].split(512))]) for f in (0, 1)])
    print("inverted noise mean/std", inv.float().mean().item(), inv.float().std().item(), flush=True)
    e0, z0, y0 = [], [], []
    for _ in range(80):
        # Neighbours share a request and differ in the seed.
        w = torch.stack([torch.randint(n, (256,), device=z.device) for n in SIZES], 1).repeat_interleave(2, 0)
        e = chain_noise((512, *z.shape[2:]), z.device)
        e0.append(e.byte()); y0.append(w); z0.append(q(sample(prior, (e-32)/SCALE, w, 16, 1.5)))
    d = dict(inv=inv, eps=torch.cat(e0), z=torch.cat(z0), y=torch.cat(y0))
    torch.save({k: v.cpu() for k, v in d.items()}, path)
    return d


def heavy(n):
    return n.endswith("w") or "skip" in n or "shared" in n


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    out = HERE/"tmp"/a.name; out.mkdir(parents=True, exist_ok=True)
    s = torch.load(HERE/"tmp"/a.ae/"ae.pt", map_location=dev, weights_only=True)
    cfg = s["args"]; c = cfg["c"]
    P = torch.load(HERE/"tmp"/a.prior/"prior.pt", map_location=dev, weights_only=True)
    prior = DiT(c, P["args"]["width"], P["args"]["depth"]).to(dev); prior.load_state_dict(P["net"]); prior.eval().requires_grad_(False)
    L = torch.load(HERE/"tmp"/a.prior/"latents.pt", map_location=dev, weights_only=True)
    z, y = L["z"], L["y"]
    X = corpus_cached(dev, None)[0]
    pair = pairs(prior, z, y, out/"pairs.pt" if not a.pairs else HERE/"tmp"/a.pairs/"pairs.pt")
    match = Match(prior, a.critic, a.cfg) if a.match else None
    del prior
    net = Sampler(c, cfg["a"], cfg["b"], a.schedule, cfg.get("pre", 0), cfg.get("mid", 0), cfg.get("flat", 0), cfg.get("repeat", 0), cfg.get("fine", 0), h=a.h, u=a.u).to(dev)
    net.dec.load_state_dict(s["dec"])
    net(pair["y"][:256], pair["eps"][:256].float())
    M = len(a.schedule)+1
    named = list(net.net.named_parameters())
    lat = torch.optim.Adam([dict(params=[p for n, p in named if heavy(n)], lr=2e-3),
                            dict(params=[p for n, p in named if not heavy(n)], lr=8e-2)], betas=(.9, .99), fused=True)
    base = [g["lr"] for g in lat.param_groups]
    t0, log = time.time(), []

    def draw(n):
        """Half drawings with their own noise, half prior samples. Later steps see true mixtures."""
        i, f, j = torch.randint(VALIDATION, z.shape[1], (n//2,), device=dev), torch.randint(2, (n//2,), device=dev), torch.randint(len(pair["z"]), (n//2,), device=dev)
        return (torch.cat((pair["inv"][f, i], pair["eps"][j])).float(), torch.cat((z[f, i], pair["z"][j])).float(), torch.cat((y[f, i], pair["y"][j])))
    for step in range(1, a.warm+1):
        for g, lr in zip(lat.param_groups, base): g["lr"] = lr*min(1, step/200)*(.03+.97*.5*(1+math.cos(math.pi*step/a.warm)))
        e, x0, w = draw(256)
        t = torch.randint(M, (256,), device=dev)
        A = torch.tensor([0, *a.schedule], device=dev, dtype=torch.float32)[t][:, None, None, None]
        x = torch.where(A > 0, blend(x0, net.noise(256), A), e)
        loss = F.mse_loss(net.net(x, t, w), x0, reduction="none").mean((1, 2, 3))/SCALE**2
        lat.zero_grad(set_to_none=True); loss.mean().backward(); nn.utils.clip_grad_norm_(net.net.parameters(), 5.); lat.step()
        log.append(torch.zeros(M, device=dev).index_reduce_(0, t, loss.detach(), "mean", include_self=False))
        if step % 1000 == 0:
            print("latent", step, [round(v, 3) for v in torch.stack(log).mean(0).tolist()], f"{(time.time()-t0)/step*1000:.0f}ms", flush=True); log = []
    if a.warmed: net.load_state_dict(torch.load(HERE/"tmp"/a.warmed, map_location=dev, weights_only=True)["net"])
    fixed_y = y[0, :32].repeat_interleave(2, 0)
    fixed_e = torch.randint(16, (4, 64, c, 8, 8), generator=torch.Generator().manual_seed(5)).sum(0).float().to(dev)+2

    @torch.no_grad()
    def show(n, name):
        with torch.random.fork_rng(["cuda"]):
            torch.manual_seed(7)
            sheet(list(n(fixed_y, fixed_e).split(8)), out/name)
    show(net, "latent.png")
    torch.save(dict(net=net.state_dict(), args=vars(a), ae=cfg), out/"warm.pt")
    vision, critic, eyes = Vision().to(dev), Asked().to(dev), Eyes().to(dev)
    detail, face = DetailCritic().to(dev), PortraitCritic().to(dev)
    D = nn.ModuleList([critic, detail, face, eyes])
    if "critics" in s: D.load_state_dict(s["critics"])
    if a.init:
        I = torch.load(HERE/"tmp"/a.init, map_location=dev, weights_only=True)
        net.load_state_dict(I.get("live", I["net"])); show(net, "start.png")
        if "critics" in I: D.load_state_dict(I["critics"])
    eyes_at, face_at = load_locator(dev, CACHE/"eyes.pt"), load_locator(dev, CACHE/"face.pt")
    if a.freeze: net.dec.requires_grad_(False)
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam([dict(params=[p for n, p in named if heavy(n)], lr=a.lr),
                            dict(params=[p for n, p in named if not heavy(n)], lr=a.lr*50)], betas=(0., .99), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    od = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0., .99), fused=True)
    AE = deepcopy(net.dec).requires_grad_(False); AE.load_state_dict(s['dec'])
    ema = deepcopy(net).requires_grad_(False)
    if a.pack:
        # From here on the network computes with the integers that TVM will store.
        from export import density, export, harden, prune
        goal_share = dict(zip(("L1", "MID", "L2", "L3", "UP1", "UP2", "RGB"), a.pack))
        packs, qe = harden(net), harden(ema)
        start = density(net, packs); print("density", start, flush=True)
    t0, log = time.time(), []
    n = a.batch
    for step in range(1, a.steps+1):
        for g, lr in zip(opt.param_groups, base): g["lr"] = lr*min(1, step/500)*(.05+.95*.5*(1+math.cos(math.pi*step/a.steps)))
        if a.pack and (step-1) % 100 == 0:
            u = min(1, step/(a.steps*.45))
            if step < a.steps*.55:   # afterwards the pattern is final
                prune(net, {k: v+(start[k]-v)*(1-u)**3 for k, v in goal_share.items()})
            for b, o in zip(ema.buffers(), net.buffers()): b.copy_(o)
            for v in packs.values(): v.update()
            for v in qe.values(): v.update()
        i, f = torch.randint(VALIDATION, z.shape[1], (n,), device=dev), torch.randint(2, (n,), device=dev)
        j = torch.randint(len(pair["z"])//2, (n//2,), device=dev).repeat_interleave(2)*2; j[1::2] += 1
        real = X[i].float()/127.5-1
        real = torch.where(f[:, None, None, None] > 0, real.flip(3), real).contiguous(memory_format=torch.channels_last)
        w = y[f, i]
        # Part of the batch starts from fresh noise, as every buyer does.
        # Its target is then the kitten that the prior makes of that same noise.
        own = torch.arange(n, device=dev) < round(n*a.paired)
        w = torch.where(own[:, None], w, pair["y"][j]); o = own[:, None, None, None]
        e, x0 = torch.where(o, pair["inv"][f, i], pair["eps"][j]).float(), torch.where(o, z[f, i], pair["z"][j]).float()
        path = net.latents(w, e)
        if match is not None:
            with torch.enable_grad(): copy = [match.study(path[-1], w) for _ in range(2)][-1]
        fake = net.dec(path[-1]).contiguous(memory_format=torch.channels_last)/127.5-1
        frame = vision.frame(n, .3)
        xy = centers(eyes_at, torch.cat((real, fake))); jit = torch.randint(-2, 3, (n, 1, 2), device=dev)
        good, mine = windows(real, xy[:n]+jit), windows(fake, xy[n:]+jit)
        with torch.no_grad():
            goal = torch.where(o, real, AE(x0)/127.5-1)
        pred, act, measured = portrait_pairs(face_at, fake, real)
        lab, rlab = w, y[f, i]; six = torch.cat((w[:, :1]//4, w[:, 1:]), 1)
        with torch.autocast(dev, dtype=torch.bfloat16):
            with torch.no_grad(): target = vision(real, frame)
            with torch.no_grad(): aim = [torch.where(own[:, None, None], p, q) for p, q in zip(target, vision(goal, frame))]
            seen = vision(fake, frame)
            D.requires_grad_(True)
            dl = critic.loss(target, seen, lab, rlab)+detail.loss(fake, real)+face.loss(act, pred)+F.relu(1-eyes(good, rlab)).mean()+F.relu(1+eyes(mine.detach(), lab)).mean()
        od.zero_grad(set_to_none=True); dl.backward(); od.step(); D.requires_grad_(False)
        weight = own.float()/own.float().mean().clamp(min=.1)
        with torch.autocast(dev, dtype=torch.bfloat16):
            T = dict(sim=a.sim*similar(aim, seen), 
                     critic=a.adv*critic.penalty(seen, lab), detail=-.4*a.gan*detail(fake).mean(), face=-.4*a.gan*face(pred).mean(), eyes=-.45*a.gan*eyes(mine, lab).mean())
        if match is not None: T["match"] = a.match*match(path[-1], w)
        if a.wide:
            # Two seeds of one request must differ as much as two kittens of the prior do.
            m = round(n*a.paired); m += m % 2; gap = lambda v: (v[m::2]-v[m+1::2]).square().flatten(1).mean(1)
            few = lambda q: 1-gap(q[0])/gap(q[1]).mean().clamp(min=1e-6)
            low = F.relu(few([F.avg_pool2d(q, 8) for q in (fake, goal)])).square().mean()
            deep = sum(F.relu(few((p, q.detach()))).square().mean() for p, q in zip(seen, aim))/len(seen)
            T["wide"] = a.wide*(low+deep)
            with torch.no_grad(): T["ratio"] = 0*low+gap(F.avg_pool2d(fake, 8)).mean()/gap(F.avg_pool2d(goal, 8)).mean()
        tone = (F.avg_pool2d(fake, 8)-F.avg_pool2d(goal, 8)).abs().mean((1, 2, 3))
        if not a.freeze:
            # The decoder must keep drawing any latent, not one favourite kitten.
            again = net.dec(z[f, i].float())/127.5-1
            with torch.autocast(dev, dtype=torch.bfloat16):
                T["anchor"] = 4*similar(target, vision(again, frame))
            T["pixels"] = 5*(again-real).abs().mean()
        T.update(tone=a.tone*tone.mean(), shape=.6*(proportions(tuple(torch.cat(tuple(q.chunk(2)[k][own] for k in (0, 1))) for q in measured), six[own])),
                 latent=a.latent*sum(((p-x0)/SCALE).square().mean() for p in path)/M,
                 edges=4*local_edges(fake, real), contour=1.5*contour_loss(fake, real),
                 grid=6*(lattice(fake, real, 8)+lattice(fake, real, 4)+seams(fake, real, 4)+.5*seams(fake, real, 8)))
        opt.zero_grad(set_to_none=True); sum(v for k, v in T.items() if k != "ratio").backward()
        nn.utils.clip_grad_norm_(net.parameters(), 20.); opt.step()
        with torch.no_grad():
            d = min(.998, 1-1/(step+1))
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1-d)
        log.append(torch.stack([dl.detach(), *(v.detach() for v in T.values())]))
        if step % 250 == 0:
            v = torch.stack(log).mean(0); log = []; assert torch.isfinite(v).all()
            print(step, "d %.2f" % v[0], *(f"{k} {u:.3f}" for k, u in zip(T, v[1:].tolist())), f"{(time.time()-t0)/step*1000:.0f}ms", flush=True)
        if step % 1000 == 0 or step == a.steps:
            show(ema, "sheet.png")
            if a.pack: print("density", density(ema, qe), "bytes", export(ema, qe, out/"model.bin"), flush=True)
            torch.save(dict(net=ema.state_dict(), live=net.state_dict(), critics=D.state_dict(), args=vars(a), ae=cfg), out/"student.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="student"); p.add_argument("--ae", default="aeP"); p.add_argument("--prior", default="prior")
    p.add_argument("--pairs"); p.add_argument("--init"); p.add_argument("--freeze", action="store_true"); p.add_argument("--seed", type=int, default=11)
    p.add_argument("--schedule", type=int, nargs="+", default=[16, 32, 48])
    p.add_argument("--h", type=int, default=160); p.add_argument("--u", type=int, default=40)
    p.add_argument("--warm", type=int, default=10000); p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=32); p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--paired", type=float, default=.5); p.add_argument("--sim", type=float, default=9.)
    p.add_argument("--adv", type=float, default=1.5); p.add_argument("--tone", type=float, default=4.); p.add_argument("--latent", type=float, default=2.)
    p.add_argument("--gan", type=float, default=1.); p.add_argument("--warmed"); p.add_argument("--pack", type=float, nargs=7, help="final density of L1 MID L2 L3 UP1 UP2 RGB"); p.add_argument("--match", type=float, default=0.); p.add_argument("--wide", type=float, default=0.); p.add_argument("--critic", type=float, default=1e-4); p.add_argument("--cfg", type=float, default=1.5)
    train(p.parse_args())
