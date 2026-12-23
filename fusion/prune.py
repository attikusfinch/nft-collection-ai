"""Offline second-order sparsification for the TVM generator.

Delete connections independently for every output channel. Compute a
compensating least-squares update on the remaining inputs after every
deletion. The runtime code omits all removed terms. Use only *training*
combinations of attributes, never the generator's evaluation panel.
"""
import torch
from network import NOISE_SCALE, NOISE_ZERO, noise_lut, shifted, conditioned
from data import training_labels


@torch.no_grad()
def covariance(teacher, batches=16, count=64):
    device = next(teacher.parameters()).device
    lut = (noise_lut().to(device).float() - NOISE_ZERO) / NOISE_SCALE
    labels = training_labels(teacher.shape.views, device, teacher.shape.extra)
    stats = []
    for l in teacher.layers:
        stats.append([torch.zeros((l.d, l.d), device=device, dtype=torch.float64),
                      torch.zeros(l.d, device=device, dtype=torch.float64), 0])
    for _ in range(batches):
        z = lut[torch.randint(256, (count, teacher.shape.z), device=device)]
        y = labels[torch.randint(len(labels), (count,), device=device)]
        y = conditioned(y,z,teacher.shape.view_codes)
        x = teacher.stem(z, y)
        for cell, layer in zip(stats, teacher.layers):
            v = shifted(x, layer.shift) if layer.shift else x
            v = v.permute(0, 2, 3, 1).reshape(-1, layer.d).contiguous()
            cell[0] += v.T @ v
            cell[1] += v.sum(0)
            cell[2] += len(v)
            x = layer(x, y)
    out = []
    for gram, total, n in stats:
        mu = total/n
        h = gram/n - torch.outer(mu, mu)
        h.diagonal().add_(h.diagonal().mean()*0.025)
        out.append(h.cpu())
    return out


@torch.no_grad()
def mask_rowwise(weight, h, ratio):
    w = weight.cpu().double().clone()
    n, d = w.shape
    inv = torch.linalg.inv(h).expand(n, d, d).clone()
    live = torch.ones_like(w, dtype=torch.bool)
    ids = torch.arange(n)
    for _ in range(int(ratio*d)):
        loss = w.square() / inv.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
        loss[~live] = torch.inf
        j = loss.argmin(1)
        direction = inv[ids, j]
        denom = direction[ids, j]
        assert (denom > 0).all()
        multiplier = direction / denom[:, None]
        w.sub_(multiplier * w[ids, j, None])
        inv.sub_(multiplier.unsqueeze(2) * direction.unsqueeze(1))
        live[ids, j] = False
    w[~live] = 0
    return w.to(weight), live.to(weight.device)


def prune(teacher, student, ratios, margin):
    assert len(ratios) == len(teacher.layers)
    grams = covariance(teacher)
    for l, g, rate in zip(student.layers[1:], grams, ratios):
        if not rate:
            continue
        assert 0 < rate < 0.95
        w, mask = mask_rowwise(l.w[:, 0].detach(), g, rate)
        with torch.no_grad():
            adjust = (l.w[:, 0]-w) @ l.center
            l.b.add_(adjust[None, :, None] / l.terms)
            l.w.copy_(w[:, None])
            l.k.fill_(8 if l.levels==127 else 7 if l.levels == 255 else 9)
            l.certify(margin)
        l.w.register_hook(lambda v, active=mask: v * active[:, None])
