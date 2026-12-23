import torch
from torch.nn import functional as F

from axes import pairwise
from profile_loss import edge_profiles, profiles
from strokes import strokes, binocular
from transport import assignment, matching_loss


def test():
    torch.manual_seed(7301)
    torch.set_num_threads(2)
    noise = torch.randn(24, 16)
    proposals = pairwise(noise)[:, :4]
    swap = torch.tensor([1, -1] * 6)
    desired = proposals[torch.randperm(12)] * swap[:, None]
    for n in (0, 5, 12):
        good = torch.arange(12) < n
        idx = assignment(desired, proposals, good)
        assert torch.equal(idx.sort().values, torch.arange(24))
        torch.testing.assert_close(pairwise(noise[idx])[good, :4], desired[good])
    for side in (128, 256):
        image = torch.rand(8, 3, side, side) * 2 - 1
        blur = F.avg_pool2d(image, 5, 1, 2).requires_grad_()
        assert edge_profiles(image, image) == 0
        assert edge_profiles(blur, image) > .1
        a = F.avg_pool2d(blur, side // 128)
        b = F.avg_pool2d(image, side // 128)
        assert matching_loss(b, b) < 1.e-5
        assert matching_loss(a, b) < matching_loss(a.roll(4, 0), b)
        def crops(t):
            return torch.cat((t[:, :, :24, :24], t[:, :, -24:, -24:]), 1)
        assert strokes(image.roll(1, 0), image) < 1.e-5
        assert binocular(crops(image.roll(1, 0)), crops(image)) < 1.e-5
        texture = strokes(blur, image)
        gaze = binocular(crops(blur), crops(image))
        assert texture > .1 and gaze > .1
        (edge_profiles(blur, image) + matching_loss(a, b) + texture + gaze).backward()
        assert torch.isfinite(blur.grad).all()
    step = (torch.arange(128) >= 57).float().expand(2, 1, 128, 128)
    ramp = F.avg_pool2d(step, 5, 1, 2, count_include_pad=False)
    # The window starting at 51 contains the entire ramp. A window
    # catching just its last pixel cannot measure the width of the edge.
    assert torch.all(profiles(step)[:, 0, :, 17] > 4.9 * profiles(ramp)[:, 0, :, 17])
    print("Latent permutation, paired motion, edge sharpness and gradient checks passed")


if __name__ == "__main__":
    test()
