"""How much does a wider denoiser gain? Validation error at each level."""
import sys, time, math, torch
from torch.nn import functional as F
from layers import Experts, blend
from prior import chain_noise
name, h, u, levels = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(v) for v in sys.argv[4].split(",")]
d = torch.load(f"tmp/{name}/latents.pt", map_location="cuda", weights_only=True); z, y = d["z"], d["y"]
torch.manual_seed(0); T = len(levels); A = torch.tensor(levels, device="cuda").float()
net = Experts(z.shape[2], h, u, T).cuda()
def go(i, f, t):
    x0 = z[f, i].float(); e = chain_noise(x0.shape, "cuda"); a = A[t][:, None, None, None]
    return (net(torch.where(a > 0, blend(x0, e, a), e), t, y[f, i])-x0).div(9.22).square().mean((1, 2, 3))
B = 256; r = lambda n, m: torch.randint(n, (m,), device="cuda")
with torch.no_grad(): go(768+r(z.shape[1]-768, B), r(2, B), r(T, B))
P = list(net.named_parameters()); big = lambda n: n.endswith("w") or "skip" in n or "shared" in n
opt = torch.optim.Adam([dict(params=[p for n, p in P if big(n)], lr=2e-3), dict(params=[p for n, p in P if not big(n)], lr=8e-2)], betas=(.9, .99), fused=True)
base = [g["lr"] for g in opt.param_groups]; N = 16000; t0 = time.time()
for s in range(1, N+1):
    for g, l in zip(opt.param_groups, base): g["lr"] = l*min(1, s/200)*(.02+.98*.5*(1+math.cos(math.pi*s/N)))
    l = go(768+r(z.shape[1]-768, B), r(2, B), r(T, B)).mean(); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    i = torch.arange(768, device="cuda")
    print(name, h, u, levels, [round(sum(go(i, 0*i, 0*i+t).mean().item() for _ in range(4))/4, 4) for t in range(T)], round(time.time()-t0), "s", flush=True)
