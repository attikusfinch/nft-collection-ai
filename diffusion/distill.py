"""Distribution matching: the big diffusion model grades the small one in latent space.

A second copy of the prior learns what the small sampler draws. Where the two
disagree, the sampler moves towards the prior (Yin et al., DMD). Two seeds of
one request must also stay as different as two kittens of the prior.
"""
import argparse, math, sys, time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
from prior import DiT, SCALE, SIZES, sample
from layers import blend, ste


def spread(z):
    """Half the mean squared distance between neighbours that share a request."""
    return ((z[::2]-z[1::2])/SCALE).square().mean((1, 2, 3))/2


class Match(nn.Module):
    def __init__(self, prior, lr=1e-4, cfg=1.5):
        super().__init__()
        self.real, self.fake, self.cfg = prior.eval().requires_grad_(False), deepcopy(prior).train(), cfg
        self.fake.requires_grad_(True)
        self.opt = torch.optim.AdamW(self.fake.parameters(), lr=lr, betas=(0., .99), weight_decay=.01, fused=True)

    def noisy(self, z):
        t = torch.rand(len(z), device=z.device)*.94+.03
        t = 1.5*t/(1+.5*t); e = torch.randn_like(z); w = t[:, None, None, None]
        return torch.lerp(z, e, w), t, w, e

    def study(self, z, y):
        """The copy learns the current samples."""
        z = (z.detach()-32)/SCALE
        x, t, _, e = self.noisy(z)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(self.fake(x, t, y).float(), e-z)
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.fake.parameters(), 1.); self.opt.step()
        return loss.detach()

    def forward(self, z, y):
        z = (z-32)/SCALE
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x, t, w, _ = self.noisy(z)
            null = torch.tensor(SIZES, device=y.device).expand_as(y)
            a, b = self.real(torch.cat((x, x)), t.repeat(2), torch.cat((y, null))).float().chunk(2)
            r = x - w*(b+self.cfg*(a-b)); f = x - w*self.fake(x, t, y).float()
            g = (f-r)/(z-r).abs().mean((1, 2, 3), keepdim=True).clamp(min=.05)
        return .5*(z-(z-g).detach()).square().mean((1, 2, 3)).mean()


def draw_words(n, device):
    y = torch.stack([torch.randint(k, (n//2,), device=device) for k in SIZES], 1)
    return y.repeat_interleave(2, 0)


def train(a):
    from ae import sheet
    from student import Sampler, heavy
    dev = "cuda"; torch.manual_seed(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    out = HERE/"tmp"/a.name; out.mkdir(parents=True, exist_ok=True)
    s = torch.load(HERE/"tmp"/a.init, map_location=dev, weights_only=True); c = s["ae"]; A = s["args"]
    net = Sampler(c["c"], c["a"], c["b"], A["schedule"], *(c.get(k, 0) for k in ("pre", "mid", "flat", "repeat")), h=A["h"], u=A["u"]).to(dev)
    net.load_state_dict(s["net"]); net.dec.requires_grad_(False)
    P = torch.load(HERE/"tmp"/a.prior/"prior.pt", map_location=dev, weights_only=True)
    prior = DiT(c["c"], P["args"]["width"], P["args"]["depth"]).to(dev); prior.load_state_dict(P["net"])
    L = torch.load(HERE/"tmp"/a.prior/"latents.pt", map_location=dev, weights_only=True); z, y = L["z"], L["y"]
    pair = {k: v.to(dev) for k, v in torch.load(HERE/"tmp"/a.pairs/"pairs.pt", weights_only=True).items()}
    match = Match(prior, a.critic, a.cfg)
    named = list(net.net.named_parameters())
    opt = torch.optim.Adam([dict(params=[p for n, p in named if heavy(n)], lr=a.lr), dict(params=[p for n, p in named if not heavy(n)], lr=a.lr*40)], betas=(0., .99), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    ema = deepcopy(net).requires_grad_(False)
    fixed_y = y[0, :32].repeat_interleave(2, 0)
    fixed_e = torch.randint(16, (4, 64, c["c"], 8, 8), generator=torch.Generator().manual_seed(5)).sum(0).float().to(dev)+2
    def goal(w, e):
        with torch.no_grad(): return spread(sample(prior, (e-32)/SCALE, w, 12, a.cfg)*SCALE+32).mean()
    w = draw_words(1024, dev); G = goal(w, net.noise(1024)); print("spread of the prior", round(G.item(), 3), flush=True)
    t0, log = time.time(), []
    for step in range(1, a.steps+1):
        for g, lr in zip(opt.param_groups, base): g["lr"] = lr*min(1, step/300)*(.05+.95*.5*(1+math.cos(math.pi*step/a.steps)))
        w = draw_words(a.batch, dev); path = net.latents(w)
        for _ in range(a.study): fl = match.study(path[-1], w)
        dm = match(path[-1], w); sp = spread(path[-1])
        # Known pairs keep every step a real denoiser.
        n = a.batch//2
        i, f, j = torch.randint(768, z.shape[1], (n//2,), device=dev), torch.randint(2, (n//2,), device=dev), torch.randint(len(pair["z"]), (n//2,), device=dev)
        x0, v = torch.cat((z[f, i], pair["z"][j])).float(), torch.cat((y[f, i], pair["y"][j])); e = torch.cat((pair["inv"][f, i], pair["eps"][j])).float()
        t = torch.randint(len(net.schedule)+1, (n,), device=dev); lv = torch.tensor([0, *net.schedule], device=dev).float()[t][:, None, None, None]
        den = ((net.net(blend(x0, e, lv), t, v)-x0)/SCALE).square().mean()
        loss = dm + a.wide*F.relu(1-sp/G).square().mean() + a.den*den
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.net.parameters(), 5.); opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, .002 if step > 500 else .02)
        log.append(torch.stack((dm.detach(), fl, sp.mean().detach(), den.detach())))
        if step % 250 == 0:
            q = torch.stack(log).mean(0).tolist(); log = []
            print(step, "match %.3f copy %.3f spread %.3f denoise %.3f" % tuple(q), f"{(time.time()-t0)/step*1000:.0f}ms", flush=True)
        if step % 1000 == 0 or step == a.steps:
            with torch.no_grad():
                sheet(list(ema(fixed_y, fixed_e).split(8)), out/"sheet.png")
                # Grade by the frozen prior: how surprising are the samples?
            torch.save(dict(net=ema.state_dict(), args=A, ae=c), out/"warm.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="d1"); p.add_argument("--init", default="s3/warm.pt"); p.add_argument("--prior", default="priorJ"); p.add_argument("--pairs", default="s3")
    p.add_argument("--steps", type=int, default=6000); p.add_argument("--batch", type=int, default=128); p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--critic", type=float, default=1e-4); p.add_argument("--study", type=int, default=2); p.add_argument("--cfg", type=float, default=1.5)
    p.add_argument("--wide", type=float, default=.5); p.add_argument("--den", type=float, default=.25)
    train(p.parse_args())
