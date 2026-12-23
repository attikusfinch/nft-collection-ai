"""Distil the seven dominant noise coordinates of Prism into an integer decoder.
Train reduced-rank spatial regressors, then fit quantized 4x4 coefficients.
Only the training split is used here. No target from the edition is needed.
"""
import numpy as np
import torch as t
from samples import inputs, data, TRAIN, CACHE, ROOT
from transform import split, join, fit_embedding

D = "cuda"
ARR = np.fromfile(ROOT / "prism" / "a" / "model.bin", "u1", 256).astype("f4")


def noise(ids):
    r = ids[:, :, 1] & 65535
    z = []
    for i in range(9):
        r = (r.astype("int64") * 1664525 + 1013904223) & 0xffffffff
        if i >= 2:
            z.append(ARR[r >> 24] - 32)
    return t.tensor(np.stack(z, 2), device=D)


def groups():
    i = np.arange(960)
    return i // 240 + (i % 2) * 8 + (i % 16 // 8) * 4


def regression(z, x, iters=5):
    n = x.shape[0]
    v = t.cat((t.ones_like(z[:, :, :1]), z), 2)
    inv = t.linalg.pinv(v)
    y = x.reshape(n, x.shape[1], -1)
    w = inv @ y
    for _ in range(iters):
        err = y - (v @ w).clamp(0, 255)
        w += inv @ err
    return w.reshape(n, -1, 128, 128)


def fit_basis(w):
    # For each site the slopes of all poses are approximated by a rank-one
    # factorization. Resolve the sign and scale along their mean response.
    a = split(w[:,1:]).mean(-1)
    mean = a.mean(0)
    b = mean.clone()
    for _ in range(6):
        gain = (a*b).sum(1) / b.square().sum(0).clamp_min(0.001)
        b = (gain[:,None]*a).sum(0) / gain.square().sum(0).clamp_min(0.001)
    # Factor scale is free. Calibrate it per spatial site to make best use
    # of the 4-bit gains without clipping too much of the noise distribution.
    err = t.full((1024,),float("inf"),device=D)
    best = t.zeros_like(b)
    gain = t.zeros_like(a[:,0])
    for level in [10,10.5,11,11.5,12,12.5,13]:
        q = (b*(256/level)).round().clamp(-127,127)
        g = ((a*q).sum(1)*256/q.square().sum(0).clamp_min(1)).round().clamp(0,15)
        loss = (a-g[:,None]*q/256).square().sum(1).mean(0)
        # Avoid saturating the hidden response on high-contrast sites.
        loss += ((q.square().sum(0).sqrt()-52).clamp_min(0)*0.005).square()
        take = loss < err
        best = t.where(take,q,best)
        gain = t.where(take,g,gain)
        err = t.minimum(loss,err)
    assert best.abs().sum(0).max().item() < 380
    return best, gain


def distil():
    t.backends.cuda.matmul.fp32_precision = "ieee"
    ids = inputs()
    np.testing.assert_array_equal(np.load(CACHE / "inputs.npy"), ids)
    z = noise(ids[:,:TRAIN])
    batch = data()
    code = np.empty((960,1024,11),dtype="i2")
    weights = np.empty((16,7,1024),dtype="i1")
    for i in range(16):
        idx = np.where(groups()==i)[0]
        assert len(idx)==60
        w = []
        for ix in np.split(idx, 5):
            x = t.tensor(batch[ix,:TRAIN], device=D).float()
            w.append(regression(z[ix],x))
        w = t.cat(w)
        basis, gain = fit_basis(w)
        # Re-estimate the intercept conditioned on the quantized model.
        # Training examples that clamp to white or black are censored.
        for j,ix in enumerate(np.split(idx,5)):
            r = slice(12*j,12*j+12)
            target = split(t.tensor(batch[ix,:TRAIN], device=D).float())
            signal = ((z[ix] @ basis + 8)/16).floor().clamp(-128,127)
            init = split(w[r,0])
            q = init.clone()
            g = gain[r]
            for step in range(4):
                prediction = q[:,None]+(signal*g[:,None]/16).unsqueeze(-1)
                residual = target - prediction.clamp(0,255)
                q += residual.mean(1)
                if step == 1:
                    update = ((residual.mean(-1)*signal).sum(1)*16 /
                              signal.square().sum(1).clamp_min(1))
                    g += update.round()
                    g.clamp_(0,15)
            w[r,0] = join(q)
        c = fit_embedding(w[:,0],gain)
        code[idx] = c.cpu().numpy()
        weights[i] = basis.cpu().numpy()
        print("branch", i, "gain", round(float(gain.mean()),2),
              "max weight sum", int(basis.abs().sum(0).max()), flush=True)
    file = CACHE / "fit.npz"
    np.savez(file, codes=code, weights=weights)
    print(file)


if __name__ == "__main__":
    distil()
