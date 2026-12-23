"""Per-filter sensitivity for integer calibration of the image generator.

Use random independent signs on JPEG coefficients or RGB pixels to measure the
diagonal of the squared output Jacobian, including clipped activations.
A filter shared across several positions buys more precision if mistakes
there have a larger effect on reconstructed pixels. The held-out pairs,
evaluation models and training images are never used during export.
"""

import torch
import torch.nn.functional as F
from network import CLIP, noise_lut, NOISE_SCALE, NOISE_ZERO, shifted, conditioned
from data import training_labels
from spectral import layout


def estimate(teacher, batches=12, count=32):
    assert (teacher.shape.spectrum or teacher.shape.coupled) and not teacher.shape.routes
    assert teacher.shape.extra and not teacher.training
    device = next(teacher.parameters()).device
    # A private RNG keeps the subsequent regression data identical when
    # comparing the weighted and uniform objectives.
    rng = torch.Generator(device=device).manual_seed(251121)
    labels = training_labels(True, device, True)
    table = (noise_lut().float().to(device) - NOISE_ZERO) / NOISE_SCALE
    if teacher.shape.spectrum:
        gain = table.new_tensor(
            [
                q * (1.0, 1.045, 0.91)[c] * (1 + 0.006 * k)
                for c, k, q in layout(teacher.shape.spectrum)
            ]
        )
    else:
        gain = table.new_tensor([1.0, 1.0, 1.0])
    output = teacher.layers[-1]
    totals = []
    for _ in range(batches):

        def draw(n, *shape):
            return torch.randint(n, shape, device=device, generator=rng)

        noise = table[draw(256, count, teacher.shape.z)]
        y = labels[draw(len(labels), count)]
        y = conditioned(y, noise, teacher.shape.view_codes)
        with torch.no_grad():
            a = teacher.stem(noise, y)
        with torch.enable_grad():
            a.requires_grad_(True)
            nodes = []
            for layer in teacher.layers[:-1]:
                a = layer(a, y)
                nodes.append(a)
            if teacher.shape.spectrum:
                v = output.mix(shifted(a, output.shift)) * output.gain[None, :, None, None]
                v = v.clamp(-64, 63)
            else:
                # Project through the shared luminance and colour terms,
                # including their cross-channel effects and saturation.
                v = output(a, y)
            signed = (2 * draw(2, *v.shape) - 1) * gain[None, :, None, None]
            grad = torch.autograd.grad(v, nodes, signed)
        with torch.no_grad():
            for i, (a, g, layer) in enumerate(zip(nodes, grad, teacher.layers)):
                power = (g * ((a > 0) & (a < CLIP))).square()
                if layer.up:
                    power = F.pixel_unshuffle(power, 2)
                row = power.double().mean((0, 2, 3))
                if i >= len(totals):
                    totals.append(row)
                else:
                    totals[i].add_(row)
    result = []
    for t in totals:
        # Regularize noisy or almost inactive filters. Do not spend the
        # entire budget on rare outliers with a large measured derivative.
        relative = (t / t.mean().clamp_min(1e-15)).clamp(0.04, 8.0).cpu()
        assert torch.isfinite(relative).all()
        result.append(relative / relative.mean())
    return result
