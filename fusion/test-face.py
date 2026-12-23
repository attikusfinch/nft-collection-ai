"""Training-side geometry, routing and autograd checks without teacher data."""
import math
import torch
from anatomy import ContrastPrior, groups, regions
from parts import PartCritic, sample, triplets, shape_loss
from data import training_labels
from face import geometry, normalized_faces, symmetry
from face_loss import (PortraitCritic, change_scene, consistency, preserve,
                       proportions, structure)


def test():
    torch.manual_seed(1675)
    torch.set_num_threads(2)
    labels = training_labels(True, "cpu", True)
    for _ in range(5):
        y = change_scene(labels)
        fixed = (0, 1, 3, 4, 5)
        assert torch.equal(y[:, fixed], labels[:, fixed])
        assert (y[:, 2] != labels[:, 2]).all()
        assert (y[:, 2] != (3 * y[:, 1] + 2) % 8).all()
        assert ((y[:, 2] >= 0) & (y[:, 2] < 8)).all()
    p = torch.tensor([[[48., 61.], [79., 61.], [63.5, 72.], [63.5, 78.]]])
    for theta in (-.4, .0, .3):
        c, s = math.cos(theta), math.sin(theta)
        r = torch.tensor([[c, s], [-s, c]])
        transformed = 1.2 * (p @ r) + 10.
        torch.testing.assert_close(geometry(transformed), geometry(p), atol=2.e-6, rtol=1.e-5)
    half = torch.rand(4, 3, 128, 64)
    images = torch.cat((half, half.flip(3)), 3)
    pts = p.repeat(len(images), 1, 1)
    target = normalized_faces(images, pts)
    assert symmetry(target).max() < 1.e-5
    right = labels[:4].clone()
    right[:, 3] = 2
    jitter = torch.zeros(4, 3)
    x = sample(images, pts, labels[:4], jitter)
    torch.testing.assert_close(sample(images, pts, right, jitter), x, atol=3.e-5, rtol=1.e-5)
    joint = torch.cat((pts, pts))
    reliable = torch.ones(len(joint), dtype=torch.bool)
    good = (joint, reliable, target.repeat(2, 1, 1, 1))
    assert structure(good) < 1.e-6 and proportions(good, labels[:4]) < 1.e-6
    assert shape_loss((x, x), good) < 1.e-5
    for size in (128, 256):
        gen = torch.rand(4, 3, size, size).requires_grad_()
        parts = triplets(gen, torch.rand_like(gen), good, labels[:4])
        a, b, bad, changed = parts
        assert torch.equal(b[~changed], bad[~changed])
        assert (b[changed] - bad[changed]).abs().mean() > .08
        assert (changed.sum(1) == 2).all()
        critic = PartCritic()
        critic.loss(parts, labels[:4]).backward()
        assert gen.grad is None
        critic.eval().requires_grad_(False)
        (shape_loss(parts, good) - critic(a, labels[:4]).mean()).backward()
        assert torch.isfinite(gen.grad).all() and gen.grad.abs().sum() > 0
    assert abs(float(consistency(images, images, pts))) < 1.e-6
    assert float(preserve(images, images, pts)) == 0
    # Both profiles should yield identical scores when mirrored. A shift
    # inside the aligned crop should cost more than the unaltered example.
    y = labels[:6].clone()
    y[:, 3] = torch.tensor([0, 0, 1, 1, 4, 4])
    y[:, 1] = torch.tensor([0, 2, 0, 2, 0, 2])
    examples = torch.rand(6, 3, 64, 64)
    prior = ContrastPrior(groups(y), regions(examples))
    ref = prior.score(examples, y)
    assert ref.abs().max() < 1.e-5
    mirror = y[2:4].clone()
    mirror[:, 3] = 2
    torch.testing.assert_close(prior.score(examples[2:4].flip(3), mirror), ref[2:4])
    shift = examples.roll(4, 2).requires_grad_()
    perturbed = (None, torch.ones(6, dtype=torch.bool), shift)
    distance = prior.loss(perturbed, y)
    assert distance > .1
    distance.backward()
    assert torch.isfinite(shift.grad).all() and shift.grad.abs().sum() > 0
    joint[:4, 2, 0] += 4
    joint.requires_grad_()
    proposal = images.roll(5, 3).requires_grad_()
    faces = normalized_faces(torch.cat((proposal, images)), joint)
    measured = (joint, reliable, faces)
    assert proportions(measured, labels[:4]) > .05
    assert structure(measured) > .05
    assert consistency(proposal, images, pts) > .2
    critic = PortraitCritic()
    a, b = faces.chunk(2)
    critic.loss(b, a).backward()
    assert proposal.grad is None
    critic.eval().requires_grad_(False)
    loss = (proportions(measured, labels[:4]) + structure(measured) +
            consistency(proposal, images, pts) + preserve(proposal, images, pts)
            - critic(a).mean())
    loss.backward()
    for t in (proposal, joint):
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    print("Face landmarks, rotation, pose, background split and gradient checks passed")


if __name__ == "__main__":
    test()
