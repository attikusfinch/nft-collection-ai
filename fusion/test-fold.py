"""Test the spatial factorization, direction quotas and zero padding."""

from dataclasses import replace
import torch
from torch.nn import functional as F
from fold_head import adapt, hidden, positions, select
from network import Generator, Shape, shifted
from axes import displacement
from landmarks import Locator
from paired_features import paired, differences


@torch.no_grad()
def exercise(d):
    shape = Shape(
        z=8,
        channels=(16, 16, 16, d),
        wide=True,
        coupled=True,
        views=True,
        extra=True,
        deep=True,
        fine=True,
        fine_words=(1, 2, 3, 4),
    )
    source = Generator(shape).eval()
    layer = source.layers[-2]
    layer.bn.weight.uniform_(-2.0, 2.0)
    layer.bn.bias.uniform_(-2.0, 2.0)
    layer.bn.running_mean.normal_()
    layer.bn.running_var.uniform_(0.07, 1.3)
    target = Generator(
        replace(
            shape,
            channels=(16, 16, 16, 4 * d),
            wide=False,
            coupled=False,
            spectrum=(36, 10),
            head_shift=16,
        )
    ).eval()
    x = torch.randn(7, 16, 16, 16)
    y = torch.tensor(
        [
            [0, 1, 0, 0, 0, 0],
            [2, 4, 1, 4, 3, 2],
            [3, 7, 7, 2, 1, 2],
            [2, 3, 4, 4, 2, 1],
            [0, 0, 6, 3, 3, 1],
            [3, 2, 1, 3, 2, 2],
            [2, 5, 6, 2, 0, 0],
        ]
    )
    before, after = positions(d, 8)
    hidden(layer, target.layers[-2], before)
    a = F.pixel_unshuffle(shifted(layer(x, y), 8), 2)[:, after]
    b = shifted(target.layers[-2](x, y), 16)
    torch.testing.assert_close(a, b)
    # If the hidden layer is narrowed, each remaining channel must
    # still see the same input site, right up to the frame boundary.
    width = max(16, d * 3)
    other, subset = adapt(source, width, (36, 10), 2, 12)
    result = shifted(other.layers[-2](x, y), 16)
    torch.testing.assert_close(a[:, subset], result)
    assert torch.isfinite(other(torch.randn(len(y), 8), y)).all()


def regression():
    x = torch.randn(175, 97, dtype=torch.float64)
    response = torch.randn(175, 32, dtype=torch.float64)
    for width in [96, 92, 64, 48, 32]:
        ids, w = select(x.T @ x, x.T @ response, torch.ones(32), width)
        assert len(ids) == len(torch.unique(ids)) == width
        restricted = x[:, torch.cat((ids, torch.tensor([96])))]
        torch.testing.assert_close(w, torch.linalg.lstsq(restricted, response).solution)
    net = Locator().eval().requires_grad_(False)
    image = torch.rand(8, 3, 128, 128, requires_grad=True)
    noise = torch.randn(8, 12)
    fit = torch.eye(12, 4), torch.ones(4)
    loss = displacement(net, noise, image, fit)
    loss.backward()
    assert torch.isfinite(image.grad).all()


def unordered():
    reference = [torch.rand(8, 10, 32) for _ in range(3)]
    reversed_pair = [v.roll(4, 0).requires_grad_() for v in reference]
    identical = [v[:4].repeat(2, 1, 1) for v in reference]
    aligned, score = paired(reference, reversed_pair)
    assert score < paired(reference, identical)[1]
    torch.testing.assert_close(score, paired(reference, reference)[1])
    for u, v in zip(aligned, reversed_pair):
        torch.testing.assert_close(u, v)
    for u, v in zip(differences(reference), differences(reversed_pair)):
        torch.testing.assert_close(u, v)
    score.backward()
    assert all(torch.isfinite(v.grad).all() for v in reversed_pair)


if __name__ == "__main__":
    unordered()
    torch.manual_seed(837535)
    torch.set_num_threads(3)
    for d in (8, 16, 24):
        exercise(d)
    regression()
    print("All folded phases, shifts, feature selections and boundaries match")
