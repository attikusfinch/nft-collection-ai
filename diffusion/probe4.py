"""Mixture of experts: weights picked by step and by a trait. Same arithmetic per image."""
from probe import *
from layers import Row, shifted, ste
SIZES=(16,12,8,5,8,2); OFF=[0,16,28,36,41,49]
class Bank(nn.Module):
    def __init__(self, d, rows, side, tokens, steps, wsteps=1, route=(), bsteps=1, mid=20.):
        super().__init__()
        self.route, self.rows, self.wsteps, self.bsteps = route, rows, wsteps, bsteps
        n = wsteps
        for r in route: n *= SIZES[r]
        base = torch.randn(rows, d)/d**.5
        self.shared = nn.Parameter(base); self.w = nn.Parameter(torch.zeros(n, rows, d)) if n > 1 else None
        self.b = nn.Parameter(torch.zeros(steps, rows, side, side))
        self.words = nn.Parameter(torch.randn(bsteps, tokens, rows, side, side)*.35) if tokens else None
        self.ready, self.mid = False, mid
    def raw(self, x, ids, t, y):
        x = shifted(x, 8)
        if self.w is None: v = F.conv2d(x, self.shared[:, :, None, None])
        else:
            k = t if self.wsteps > 1 else t*0
            for r in self.route: k = k*SIZES[r]+y[:, r]
            v = torch.einsum("nrd,ndhw->nrhw", self.shared+self.w[k], x)
        v = v+self.b[t]
        if self.words is not None:
            tb = t if self.bsteps > 1 else t*0
            v = v+sum(self.words[tb, ids[:, i]] for i in range(6))
        return v
    def forward(self, x, ids, t, y, extra=0):
        if not self.ready:
            with torch.no_grad():
                v = F.conv2d(shifted(x, 8), self.shared[:, :, None, None]); s = 11/v.std((0, 2, 3)).clamp(min=1e-4)
                self.shared.mul_(s[:, None]); self.b.copy_((self.mid-v.mean((0, 2, 3))*s)[None, :, None, None].expand_as(self.b))
                if self.words is not None: self.words.mul_(11)
            self.ready = True
        v = self.raw(x, ids, t, y)+extra
        return ste(v, v.floor()).clamp(0, 63)
class Moe(nn.Module):
    def __init__(self, c, steps, h=160, u=40, words=(1, 1, 0, 0), ws=1, bs=1, routes=((), (), (), ())):
        super().__init__(); self.u = u; W = [51*k for k in words]
        self.l1 = Bank(c, h, 8, W[0], steps, ws, routes[0], bs); self.mid = Bank(4*u, 4*u, 4, W[1], steps, ws, routes[1], bs)
        self.l2 = Bank(h+u, h, 8, W[2], steps, ws, routes[2], bs); self.l3 = Bank(h+c, c, 8, W[3], steps, ws, routes[3], bs, mid=32.)
        self.sw = nn.Parameter(torch.full((steps, c, 1, 1), .5)); self.register_buffer("off", torch.tensor(OFF))
    def forward(self, x, t, y):
        ids = y+self.off; h1 = self.l1(x, ids, t, y)
        m = F.pixel_shuffle(self.mid(F.pixel_unshuffle(h1[:, :self.u], 2), ids, t, y), 2)
        h2 = self.l2(torch.cat((h1, m), 1), ids, t, y)
        return self.l3(torch.cat((h2, x), 1), ids, t, y, self.sw[t]*(x-32))
def go(name, **k):
    z, y, P = data()
    import probe
    net = None
    try: fit(lambda c, T: Moe(c, T, **k), z, y, P, [0, 16, 32, 48], name=name, steps=6000)
    except AttributeError as e: print(name, e)
if __name__ == "__main__":
    s = open("probe.py").read()
    go("base")
    go("words everywhere", words=(1, 1, 1, 1))
    go("words everywhere/step", words=(1, 1, 1, 1), bs=4)
    go("weights/step", words=(1, 1, 1, 1), ws=4)
    go("weights/step+routes", words=(1, 1, 1, 1), ws=4, routes=((5,), (3,), (1,), (2,)))
