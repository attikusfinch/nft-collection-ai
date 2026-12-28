from probe2 import *
from layers import Decoder
from ae import sheet
z, y, P = data(); s = torch.load("tmp/aeP/ae.pt", map_location=dev, weights_only=True)
dec = Decoder(64, 64, 32).to(dev); dec.load_state_dict(s["dec"])
L = [0]+list(range(4, 64, 4))
net = fit(lambda c, T: Skip(c, steps=T, h1=160, h2=160, u=40, v=40), z, y, P, L, name="16 levels 160", steps=10000)
w = y[0, :16].repeat_interleave(2, 0); rows = []
with torch.no_grad():
    for stride in (4, 2, 1):
        for ddim in (0, 1):
            torch.manual_seed(5); e = chain_noise((32, 64, 8, 8), dev); x = e
            idx = list(range(0, 16, stride))
            for j, i in enumerate(idx):
                x0 = net(x, torch.full((32,), i, device=dev), w)
                if j+1 < len(idx):
                    a, b = L[i], L[idx[j+1]]
                    n = ((64*x-a*x0)/(64-a)).clamp(0, 63) if ddim else chain_noise(e.shape, dev)
                    x = ((b*x0+(64-b)*n+32)/64).floor()
            rows += list(dec(x0)[:16].split(16))
            print(stride, ddim, "latent std", x0.std((0)).mean().item())
sheet(rows, "tmp/steps.png")
