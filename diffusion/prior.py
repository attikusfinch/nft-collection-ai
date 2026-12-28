"""Large float diffusion model over the small latent. It teaches the TVM network.

A rectified flow, as in SD3 and FLUX, on 8x8xC latents. Its deterministic
noise -> image trajectories give the student a true pairing between each seed
and a kitten, so that the student does not have to invent (and collapse) one.
"""
import argparse, math, sys, time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
SIZES = (16, 12, 8, 5, 8, 2)   # coat*4+breed, hat, world, view, neck, style
SCALE = 9.22                   # deviation of the on-chain noise


class DiT(nn.Module):
    def __init__(self, c, width=512, depth=12, heads=8):
        super().__init__()
        self.inp, self.pos = nn.Linear(c, width), nn.Parameter(torch.randn(1, 64, width)*.02)
        self.words = nn.ModuleList(nn.Embedding(n+1, width) for n in SIZES)  # last = dropped
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            n1=nn.LayerNorm(width, elementwise_affine=False), n2=nn.LayerNorm(width, elementwise_affine=False),
            qkv=nn.Linear(width, 3*width), proj=nn.Linear(width, width),
            mlp=nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width)),
            ada=nn.Sequential(nn.SiLU(), nn.Linear(width, 6*width)))) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, c)
        self.last = nn.Sequential(nn.SiLU(), nn.Linear(width, 2*width))
        self.heads = heads
        for b in self.blocks:
            nn.init.zeros_(b["ada"][1].weight); nn.init.zeros_(b["ada"][1].bias)
        nn.init.zeros_(self.last[1].weight); nn.init.zeros_(self.last[1].bias); nn.init.zeros_(self.out.weight)

    def forward(self, x, t, y):
        """x: n,c,8,8 in unit scale; t in [0,1], 1 = pure noise. Predicts noise - data."""
        n = len(x)
        h = self.inp(x.flatten(2).transpose(1, 2)) + self.pos
        f = torch.exp(-math.log(10000)*torch.arange(128, device=x.device)/128)
        a = 1000*t[:, None]*f
        e = self.time(torch.cat((a.cos(), a.sin()), 1)) + sum(w(y[:, i]) for i, w in enumerate(self.words))
        tok = torch.stack([w(y[:, i]) for i, w in enumerate(self.words)], 1)
        h = torch.cat((tok, h), 1)
        for b in self.blocks:
            s1, g1, a1, s2, g2, a2 = b["ada"](e)[:, None].chunk(6, 2)
            q, k, v = b["qkv"](b["n1"](h)*(1+g1)+s1).view(n, h.shape[1], 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            h = h + a1*b["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, h.shape[1], -1))
            h = h + a2*b["mlp"](b["n2"](h)*(1+g2)+s2)
        s, g = self.last(e)[:, None].chunk(2, 2)
        return self.out(self.norm(h[:, len(SIZES):])*(1+g)+s).transpose(1, 2).reshape_as(x)


def drop(y, p):
    null = torch.tensor(SIZES, device=y.device)
    every = torch.rand(len(y), 1, device=y.device) < p
    some = torch.rand(y.shape, device=y.device) < .05
    return torch.where(every | some, null, y)


@torch.no_grad()
def sample(net, eps, y, steps=24, cfg=2.):
    """Heun integration from noise to data. eps in unit scale."""
    x, null = eps, torch.tensor(SIZES, device=y.device).expand_as(y)
    ts = torch.linspace(1, 0, steps+1, device=x.device)
    ts = 1.5*ts/(1+.5*ts)

    def v(x, t):
        t = t.expand(len(x)*2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = net(torch.cat((x, x)), t, torch.cat((y, null))).float().chunk(2)
        return b + cfg*(a-b) if t[0] < .98 else a
    for i in range(steps):
        d = v(x, ts[i])
        z = x + (ts[i+1]-ts[i])*d
        if i < steps-1:
            d = .5*(d + v(z, ts[i+1]))
            z = x + (ts[i+1]-ts[i])*d
        x = z
    return x


def chain_noise(shape, device):
    """Same distribution as on chain: 2 + the sum of four random nibbles."""
    return torch.randint(16, (4, *shape), device=device).sum(0).float() + 2


def view_flip(y):
    y = y.clone()
    v = y[:, 3]
    y[:, 3] = torch.where(v == 1, 2, torch.where(v == 2, 1, v))
    return y


def train(a):
    from ae import corpus_cached, sheet, quant
    from layers import Decoder, Encoder
    from breeds import VALIDATION
    dev = "cuda"
    torch.manual_seed(3)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    out = HERE/"tmp"/a.name; out.mkdir(parents=True, exist_ok=True)
    s = torch.load(HERE/"tmp"/a.ae/"ae.pt", map_location=dev, weights_only=True)
    c = s["args"]["c"]
    enc, dec = Encoder(c, fine=s["args"].get("fine", 0)).to(dev), Decoder(c, s["args"]["a"], s["args"]["b"], pre=s["args"].get("pre", 0), mid=s["args"].get("mid", 0), flat=s["args"].get("flat", 0), repeat=s["args"].get("repeat", 0), fine=s["args"].get("fine", 0)).to(dev)
    enc.load_state_dict(s["enc"]); dec.load_state_dict(s["dec"])
    x, y, k = corpus_cached(dev, None)
    y = y.clone(); y[:, 0] = 4*y[:, 0] + k
    with torch.no_grad():
        z = [torch.cat([quant(enc((t.flip(3) if f else t).float()/127.5-1)).byte() for t in x.split(128)]) for f in (0, 1)]
    z, y = torch.stack(z), torch.stack((y, view_flip(y)))
    n = len(x); del x, enc; torch.cuda.empty_cache()
    torch.save(dict(z=z.cpu(), y=y.cpu()), out/"latents.pt")
    u = (z.float()-32)/SCALE
    net = DiT(c, a.width, a.depth).to(dev)
    ema = deepcopy(net).requires_grad_(False)
    print("parameters", sum(p.numel() for p in net.parameters())/1e6, "latent std", u.std().item(), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .99), weight_decay=.02, fused=True)
    run = torch.compile(net) if a.compile else net
    t0, log = time.time(), []
    for step in range(1, a.steps+1):
        for g in opt.param_groups: g["lr"] = a.lr*min(1, step/1000)*(.05+.95*.5*(1+math.cos(math.pi*step/a.steps)))
        i, f = torch.randint(VALIDATION, n, (a.batch,), device=dev), torch.randint(2, (a.batch,), device=dev)
        d, w = u[f, i], y[f, i]
        e = (chain_noise(d.shape, dev)-32)/SCALE
        t = torch.sigmoid(torch.randn(a.batch, device=dev)+.3)
        xt = torch.lerp(d, e, t[:, None, None, None])
        with torch.autocast(dev, dtype=torch.bfloat16):
            loss = F.mse_loss(run(xt, t, drop(w, .1)).float(), e-d)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q.detach(), min(.0005, 1.) if step > 2000 else .02)
        log.append(loss.detach())
        if step % a.log == 0:
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                d, w = u[0, :VALIDATION], y[0, :VALIDATION]
                g = torch.Generator(dev).manual_seed(0)
                e = torch.randn(d.shape, device=dev, generator=g); t = torch.rand(len(d), device=dev, generator=g)
                val = F.mse_loss(ema(torch.lerp(d, e, t[:, None, None, None]), t, w).float(), e-d)
            print(step, round(torch.stack(log).mean().item(), 4), "val", round(val.item(), 4), f"{(time.time()-t0)/step*1000:.0f}ms", flush=True); log = []
        if step % a.every == 0 or step == a.steps:
            g = torch.Generator(dev).manual_seed(1)
            w = y[0, :32].repeat_interleave(2, 0)
            e = torch.randn((64, c, 8, 8), device=dev, generator=g)
            r = dec((sample(ema, e, w)*SCALE+32).round().clamp(0, 63))
            sheet(list(r.split(8)), out/"sheet.png")
            torch.save(dict(net=ema.state_dict(), args=vars(a), c=c), out/"prior.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="prior"); p.add_argument("--ae", default="ae32")
    p.add_argument("--width", type=int, default=512); p.add_argument("--depth", type=int, default=12)
    p.add_argument("--steps", type=int, default=40000); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--every", type=int, default=5000)
    p.add_argument("--log", type=int, default=1000)
    p.add_argument("--compile", action="store_true")
    train(p.parse_args())
