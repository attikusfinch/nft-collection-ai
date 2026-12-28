"""Latent-only capacity probe: how close is a TVM-sized denoiser to the prior?"""
import sys, time, math, torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from layers import Denoiser, blend
from prior import DiT, SCALE, chain_noise
HERE = Path(__file__).resolve().parent
dev = "cuda"
VAL = 768

def data(prior="prior", pairs="s1"):
    L = torch.load(HERE/"tmp"/prior/"latents.pt", map_location=dev, weights_only=True)
    P = torch.load(HERE/"tmp"/pairs/"pairs.pt", map_location=dev, weights_only=True)
    return L["z"], L["y"], P

@torch.no_grad()
def reference(z, y, levels, prior="prior"):
    P = torch.load(HERE/"tmp"/prior/"prior.pt", map_location=dev, weights_only=True)
    net = DiT(P["c"], P["args"]["width"], P["args"]["depth"]).to(dev); net.load_state_dict(P["net"])
    d, w = (z[0, :VAL].float()-32)/SCALE, y[0, :VAL]
    out = []
    for a in levels:
        t = 1-a/64; e = (chain_noise(d.shape, dev)-32)/SCALE; x = (1-t)*d+t*e
        with torch.autocast("cuda", dtype=torch.bfloat16): v = net(x, torch.full((VAL,), t, device=dev), w).float()
        out.append(F.mse_loss(x-t*v, d).item())
    return out

def fit(make, z, y, P, levels, steps=4000, bs=256, name="", lr=2e-3, quiet=False):
    torch.manual_seed(0)
    net = make(z.shape[2], len(levels)).to(dev)
    A = torch.tensor(levels, device=dev, dtype=torch.float32)
    def batch(n, val=False):
        i = torch.randint(0, VAL, (n,), device=dev) if val else torch.randint(VAL, z.shape[1], (n,), device=dev)
        f = torch.randint(2, (n,), device=dev); t = torch.randint(len(levels), (n,), device=dev)
        x0 = z[f, i].float(); a = A[t][:, None, None, None]
        x = torch.where(a > 0, blend(x0, chain_noise(x0.shape, dev), a), P["inv"][f, i].float())
        return x, t, y[f, i], x0
    x, t, w, x0 = batch(1024); net(x, t, w)
    ps = list(net.named_parameters())
    opt = torch.optim.Adam([dict(params=[p for n, p in ps if n.endswith("w") or "shared" in n], lr=lr), dict(params=[p for n, p in ps if not (n.endswith("w") or "shared" in n)], lr=.08)], betas=(.9, .99), fused=True)
    base = [g["lr"] for g in opt.param_groups]; t0 = time.time()
    for s in range(1, steps+1):
        for g, l in zip(opt.param_groups, base): g["lr"] = l*min(1, s/200)*(.03+.97*.5*(1+math.cos(math.pi*s/steps)))
        x, t, w, x0 = batch(bs)
        loss = F.mse_loss(net(x, t, w), x0)/SCALE**2
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step()
    with torch.no_grad():
        x, t, w, x0 = batch(4096); tr = F.mse_loss(net(x, t, w), x0).item()/SCALE**2
        err = torch.zeros(len(levels), device=dev); c = err.clone()
        for _ in range(8):
            x, t, w, x0 = batch(1024, True)
            e = ((net(x, t, w)-x0)/SCALE).square().mean((1, 2, 3)); err.index_add_(0, t, e); c.index_add_(0, t, torch.ones_like(e))
    m = sum((l.shared if hasattr(l, "shared") else l.w).numel()*(1 if n == "mid" else 4) for n, l in (net.e[0] if hasattr(net, 'e') else net).named_children())
    print(f"{name:28s}", [round(v, 3) for v in (err/c).tolist()], f"train {tr:.3f} mul/step {m} sec {time.time()-t0:.0f}", flush=True)
    return net

if __name__ == "__main__":
    z, y, P = data(); L = [0, 16, 32, 48]
    mean = z.float().mean((0, 1)); print("no information", ((z[:, :VAL].float()-mean)/SCALE).square().mean().item())
    print("prior", [round(v, 3) for v in reference(z, y, L)], flush=True)
    for name, k in {"96/96/24": {}, "160/160/40": dict(h1=160, h2=160, u=40, v=40), "128/128/60": dict(h1=128, h2=128, u=60, v=60)}.items():
        fit(lambda c, T: Denoiser(c, steps=T, **k), z, y, P, L, name=name)
