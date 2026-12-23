"""Recover the response of a compressed integer network at fixed filter cost.

Only word intercepts and the final offset can move. All multiplies,
exponents, supports and grouping of the byte grids remain fixed. The
teacher is the uncompressed generator on new *training* descriptions.
Only the final discrete tensors are exported. No training pairs are saved.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from data import training_labels
from network import noise_lut, conditioned, shifted, NOISE_ZERO, NOISE_SCALE
from spectral import layout


class Adjust(nn.Module):
    @torch.no_grad()
    def __init__(self, layer):
        super().__init__()
        assert layer.route < 0
        self.stem, self.step, self.up, self.side = (
            layer.stem,
            layer.step,
            layer.up,
            layer.side,
        )
        self.levels = layer.levels
        self.growth = layer.growth
        w, b, s = layer.discrete()
        self.register_buffer("weight", w)
        self.register_buffer("base", b)
        self.register_buffer("scale", s[None, :, None])
        self.register_buffer("offsets", layer.offsets)
        self.has_words = layer.has_words
        unit = w.new_ones((len(b), len(w), 1))
        if self.has_words:
            assert "units" in layer.narrow
            self.anchor = layer.narrow["anchor"]
            self.groups = layer.sizes
            self.register_buffer("units", w.new_tensor(layer.narrow["units"])[:, None])
            for i, (v, t) in enumerate(
                zip(unit.split(self.groups, 0), b.split(self.groups, 0))
            ):
                if i != self.anchor:
                    v.copy_(self.units if t.any() else w.new_zeros(()))
        self.register_buffer("unit", unit)
        self.delta = nn.Parameter(torch.zeros_like(b))

    def grid(self):
        rate = self.scale / self.unit.clamp_min(1.0)
        v = self.delta * rate
        return self.base + self.unit * (v + (v.round() - v).detach())

    def forward(self, x, y):
        w, b = self.weight, self.grid()
        if self.stem:
            t = F.linear(x, w.flatten(0, 1)).view(len(x), -1, self.side, self.side)
        else:
            x = shifted(x, self.step) if self.step else x
            t = F.conv2d(x, w[:, 0, :, None, None])
        offset = (
            b[y + self.offsets].sum(1).reshape_as(t) if self.has_words else b[..., None]
        )
        t = (t + offset) / self.scale[..., None]
        v = (t + (t.floor() - t).detach()).clamp(0, self.levels)
        return F.pixel_shuffle(v, self.growth) if self.up else v

    @torch.no_grad()
    def project(self, layer):
        from quantize import bounds

        # Keep each of the fast range tests valid, including full-mask
        # rows. Shift every group minimum into the uncompressed anchor.
        w = self.weight
        initial = self.base
        lo, hi, *_ = bounds(w, initial)
        threshold = (self.levels + 1) * self.scale[0, :, 0]
        low = torch.where(
            lo >= 0,
            0.0,
            torch.where(lo >= threshold - 32768, threshold - 32768, -32768.0),
        )
        high = torch.where(
            hi < threshold,
            threshold - 1,
            torch.where(hi < 2 * threshold, 2 * threshold - 1, 32767.0),
        ).clamp_max(32767.0)
        lower = low[:, None] - w.clamp_max(0).sum(2) * 63
        upper = high[:, None] - w.clamp_min(0).sum(2) * 63
        desired = self.grid().round()
        resets = 0
        if self.has_words:
            groups = [a.clone() for a in desired.split(self.groups)]
            anchor = groups[self.anchor]
            rest = torch.zeros_like(anchor[0])
            for i, v in enumerate(groups):
                if i == self.anchor:
                    continue
                origin = v.amin(0)
                anchor.add_(origin)
                v.sub_(origin)
                rest.add_(v.amax(0))
            # A position whose range widened too far can keep its old
            # weights independently of all the others.
            invalid = (rest > 255 * self.units) | (upper - rest < lower)
            resets = int(invalid.sum())
            anchor.copy_(torch.maximum(lower, torch.minimum(anchor, upper - rest)))
            valid = torch.where(invalid[None], initial, torch.cat(groups))
        else:
            valid = desired.clamp(min=lower, max=upper)
        # Install the exact integer grid at the centre of each bin.
        scaled = layer.w * self.scale.transpose(0, 1)
        offset = ((scaled - w) * layer.center).sum(2) + self.scale[0] * 0.5
        target = (valid - layer.bias_shift(offset)) / self.scale
        layer.b.copy_(target)
        layer.certify()
        wt, actual, s = layer.discrete()
        assert (
            torch.equal(w, wt)
            and torch.equal(s, self.scale.flatten())
            and torch.equal(valid, actual)
        )
        return resets


@torch.no_grad()
def coefficients(teacher, z, y):
    x = teacher.stem((z - NOISE_ZERO) / NOISE_SCALE, y)
    for layer in teacher.layers[:-1]:
        x = layer(x, y)
    out = teacher.layers[-1]
    v = out.mix(shifted(x, out.shift)) * out.gain[None, :, None, None]
    return v.round().clamp(-64, 63) + 64


def recover(teacher, student, steps, lr=0.014, batch=32, face_weight=0.):
    assert student.extra and (student.spectrum or teacher.shape.coupled) and steps > 0
    # Several prompts in one batch can index the same embedding. Parallel
    # accumulation of their gradient contributions is order-dependent.
    # A tiny roundoff difference can eventually cross a quantizer boundary.
    # Fix the order for a reproducible CPU release, restoring caller policy.
    threads = torch.get_num_threads()
    cpu = student.layers[0].w.device.type == "cpu"
    try:
        if cpu:
            torch.set_num_threads(1)
        return _recover(teacher, student, steps, lr, batch, face_weight)
    finally:
        if cpu:
            torch.set_num_threads(threads)


def _recover(teacher, student, steps, lr, batch, face_weight):
    device = student.layers[0].w.device
    net = nn.ModuleList(Adjust(layer) for layer in student.layers)
    opt = torch.optim.Adam(
        net.parameters(), lr=lr, betas=(0.9, 0.99), fused=device.type == "cuda"
    )
    labels = training_labels(True, device, True)
    table = noise_lut().float().to(device)
    # Per-coefficient squared errors sum to per-block energy before
    # decoding. A soft L1 tail limits the effect of unusually large errors.
    factors = ([
        q * q * (1.0, 1.09, 0.83)[c] * (1 + 0.012 * k) / 64
        for c, k, q in layout(student.spectrum)
    ] if student.spectrum else [1 / 3] * 3)
    gain = table.new_tensor(factors)[None, :, None, None]
    if face_weight:
        assert face_weight > 0
        # Smooth spatial weighting in pixel coordinates or at block
        # centers. No face lookup, image or locator file is required.
        side = teacher.shape.size // (8 if student.spectrum else 1)
        axis = (torch.arange(side, device=device) + .5) / side
        v, u = torch.meshgrid(axis, axis, indexing="ij")
        distance = ((u-.5)/.206).square() + ((v-.525)/.154).square()
        mask = 1 + face_weight * torch.exp(-.5*distance)
        mask /= mask.mean()
    rolling = []
    for j in range(steps):
        z = table[torch.randint(256, (batch, student.z), device=device)]
        y = labels[torch.randint(len(labels), (batch,), device=device)]
        internal = conditioned(y, z, student.view_codes, NOISE_ZERO)
        with torch.no_grad():
            if student.spectrum:
                ref = coefficients(teacher, z, internal)
            else:
                ref = 127.5 * (teacher((z - NOISE_ZERO) / NOISE_SCALE, y) + 1)
        x = z
        for layer in net:
            x = layer(x, internal)
        if j == 0:
            with torch.no_grad():
                assert torch.equal(x, student.raw(z, y))
        err = ((x - ref).square() * gain).sum(1)
        absolute = (err + 4).sqrt()
        loss = (absolute * mask if face_weight else absolute).mean()
        opt.param_groups[0]["lr"] = lr * (
            0.06 + 0.94 * (0.5 + 0.5 * math.cos(j * math.pi / steps))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        rolling.append(err.detach().mean())
        if (j + 1) % 200 == 0 or j == steps - 1:
            print(
                "intercepts",
                j + 1,
                "rms",
                float(torch.stack(rolling).mean().sqrt()),
                flush=True,
            )
            rolling = []
    counts = [m.project(layer) for m, layer in zip(net, student.layers)]
    report = dict(steps=steps, lr=lr, batch=batch, revertedPositions=counts)
    if face_weight:
        report["faceWeight"] = face_weight
    return report
