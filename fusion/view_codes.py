"""Allocate spatial capacity to latent variation without adding a new layer.

Choose two orthogonal directions that already move the face in the parent
generator. Fold the orthogonal change of basis into the input matrix, then
split each camera embedding into four identical, trainable copies. The
four regions share all filters and do not depend on the other attributes.
No individual training image, seed or prompt is an embedding key.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256

import torch
from axes import measure
from data import training_labels, samples
from landmarks import load_locator
from network import load_generator, noise_lut, NOISE_SCALE, NOISE_ZERO
from train import save_atomic
from vocabulary import CACHE


@torch.no_grad()
def orientation(g, locator, batches):
    assert g.shape.extra and g.shape.size == 128 and g.shape.z >= 4
    device = next(g.parameters()).device
    labels = training_labels(True, device, True)
    table = (noise_lut().float().to(device) - NOISE_ZERO) / NOISE_SCALE
    inputs, responses = [], []
    for _ in range(batches):
        y = labels[torch.randint(len(labels), (32,), device=device)].repeat(2, 1)
        z = table[torch.randint(256, (len(y), g.shape.z), device=device)]
        coords, valid = measure(locator, g(z, y))
        keep = valid.view(2, -1).all(0)
        for source, out in ((z, inputs), (coords, responses)):
            a, b = source.chunk(2)
            out.append((a - b)[keep].cpu().double())
    x, y = torch.cat(inputs), torch.cat(responses)
    assert len(x) > g.shape.z * 3
    # Winsorize isolated landmark errors before the regression. Keep the
    # relative scale of horizontal, vertical, distance and tilt changes.
    y = y.clamp(-8, 8)
    matrix = torch.linalg.solve(x.T @ x + torch.eye(x.size(1)) * .01, x.T @ y)
    basis, values, _ = torch.linalg.svd(matrix, full_matrices=True)
    return basis.float().to(device), values.tolist()


@torch.no_grad()
def expand(parent, rotation):
    shape = parent.shape
    assert not shape.routes and shape.extra and shape.view_codes == 1
    torch.testing.assert_close(rotation.T @ rotation, torch.eye(shape.z, device=rotation.device))
    net = deepcopy(parent)
    net.shape = replace(shape, view_codes=4)
    net.stem.affine.weight.copy_(parent.stem.affine.weight @ rotation)
    for module in (net.stem, *net.layers):
        if module.factors:
            module.factors.expand_views(4)
    return net


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(10922)
    src = CACHE / args.source
    folder = CACHE / args.name
    folder.mkdir(exist_ok=True, parents=True)
    parent, saved = load_generator(src, args.device)
    locator = load_locator(args.device)
    assert locator.digest == saved["eyeAnnotations"]
    matrix, strength = orientation(parent, locator, args.batches)
    net = expand(parent, matrix)
    z, y = samples(net.shape.z, args.device, views=True, extra=True)
    with torch.inference_mode():
        torch.testing.assert_close(net(z, y), parent(z @ matrix.T, y), atol=5.e-5, rtol=1.e-4)
    cfg = dict(saved["args"])
    info = dict(source=sha256(src.read_bytes()).hexdigest(), strengths=strength,
                rotation=matrix.cpu().tolist(), options=vars(args))
    if "retouch" in cfg:
        info["previous"] = cfg.pop("retouch")
    cfg["view_init"] = info
    save_atomic({**saved, "args": cfg, "shape": asdict(net.shape),
                 "generator": net.state_dict()}, folder / "initial.pt")
    print("Camera embeddings initialized", args.name, "directions", strength, net.cost())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batches", type=int, default=24)
    main(p.parse_args())
