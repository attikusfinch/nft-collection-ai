from probe import *
from layers import Row, ste, SIZES, OFFSETS
class Skip(Denoiser):
    """EDM style: result = clamp(net + s[t]*(x-32))"""
    def __init__(self, c, steps=4, **k):
        super().__init__(c, steps=steps, **k)
        self.sw = nn.Parameter(torch.full((steps, 1, 1, 1), .5))
    def forward(self, x, t, y):
        ids = y+self.offsets
        h1 = self.l1(x, ids, t); m = F.pixel_shuffle(self.mid(F.pixel_unshuffle(h1[:, :self.u], 2), ids, t), 2)
        h2 = self.l2(torch.cat((h1, m), 1), None, t); z = torch.cat((h2, x), 1)
        if not self.l3.ready: self.l3.calibrate(z, None)
        v = self.l3.raw(z, None, t)+self.sw[t]*(x-32)
        return ste(v, v.floor()).clamp(0, 63)
class Experts(nn.Module):
    def __init__(self, c, steps=4, kind=Skip, **k):
        super().__init__(); self.e = nn.ModuleList(kind(c, steps=1, **k) for _ in range(steps))
        # words shared between steps, only the matrices and time biases differ
        for d in self.e[1:]:
            with torch.no_grad():
                d.l1.words.copy_(self.e[0].l1.words); d.mid.words.copy_(self.e[0].mid.words)
    def forward(self, x, t, y):
        out = torch.zeros_like(x)
        for i, d in enumerate(self.e):
            m = t == i
            if m.any(): out = out.index_put((m.nonzero()[:, 0],), d(x[m], t[m]*0, y[m]))
        return out
if __name__ == "__main__":
    z, y, P = data(); L = [0, 16, 32, 48]
    for a in (16, 32, 48):
        fit(lambda c, T: Skip(c, steps=T), z, y, P, [a], name=f"only {a} 96")
    fit(lambda c, T: Skip(c, steps=T, h1=160, h2=160, u=40, v=40), z, y, P, [48], name="only 48 160")
    fit(lambda c, T: Skip(c, steps=T, h1=160, h2=160, u=40, v=40), z, y, P, [48], name="only 48 160 slow", steps=12000)
