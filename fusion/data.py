"""Reproducible sample split and previews used only during offline training."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from network import noise_lut, NOISE_ZERO, NOISE_SCALE
from vocabulary import CACHE, combinations, holdout


def dataset(rounds, start=0, device="cuda", size=64, neck=0, style=0, *, native=False):
    expected = np.array(combinations(), np.int32)
    assert len(expected) == 224 and len(combinations(True)) == 32
    seq = style*4+neck
    assert 0 <= style < 3 and 0 <= neck < 4
    if seq:
        path = CACHE/f"extras/style-{style}-neck-{neck}"
        first = 73000000 + 100000*seq
    else:
        path = CACHE/"kitten-256"
        first = 68000000
    if native:
        path = CACHE/f"native256/style-{style}-neck-{neck}"
    original = 256 if native else 128
    assert size <= original, "Never upsample a lower-resolution dataset for training"
    frames, labels, views = [], [], []
    digest = sha256()
    all_seeds = set()
    for r in range(start, start + rounds):
        with np.load(path / f"round-{r:03}.npz", allow_pickle=False) as f:
            x, y, pose, seeds = f["x"], f["labels"], f["views"], f["seeds"]
        ids = seeds - first - 1024 * r
        np.testing.assert_array_equal(np.sort(ids), np.arange(224))
        np.testing.assert_array_equal(y, expected[ids])
        np.testing.assert_array_equal(pose, (r + ids * 3 + seq) % 4)
        assert not any(holdout(a, b) for c, a, b in y)
        assert x.shape == (224, original, original, 3) and x.dtype == np.uint8
        all_seeds.update(seeds.tolist())
        for v in (x, y, pose, seeds):
            digest.update(v.tobytes())
        t = torch.as_tensor(x, device=device).permute(0, 3, 1, 2)
        if size != original:
            t = F.interpolate(t.float(), size=size, mode="bicubic", antialias=True)
            t = t.round().clamp(0, 255).byte()
        frames.append(t.contiguous(memory_format=torch.channels_last))
        labels.append(torch.as_tensor(y, device=device, dtype=torch.long))
        views.append(torch.as_tensor(pose, device=device, dtype=torch.long))
    assert len(all_seeds) == 224 * rounds
    return torch.cat(frames), torch.cat(labels), torch.cat(views), digest.hexdigest()


def extended_dataset(rounds=8, device="cuda", size=64, validation=False, styles=3, *, native=False):
    # Balanced cohorts. For matching attire/style proportions we use
    # eight rounds of each combination. The next round is for validation.
    assert 1 <= rounds <= 8 and 1 <= styles <= 3
    frames, labels, poses = [], [], []
    sha = sha256()
    for style in range(styles):
        for neck in range(4):
            start = (8 if style or neck else 36) if validation else 0
            x, y, view, digest = dataset(1 if validation else rounds, start, device, size, neck, style, native=native)
            frames.append(x)
            # Append the mirror-dependent view in batch(), between world
            # and neck. The extra factors are independent integer labels.
            labels.append(torch.cat((y, y.new_tensor([neck, style]).expand(len(y), 2)), 1))
            poses.append(view)
            sha.update(bytes([neck, style]))
            sha.update(bytes.fromhex(digest))
    return torch.cat(frames), torch.cat(labels), torch.cat(poses), sha.hexdigest()


def label_view(view, flip):
    # The teacher asks for left, front, tilted and looking up. The mirror
    # image of a left view supplies the right view, not the same label.
    return torch.where(view == 1, 1 + flip.long(), view + (view >= 2).long())


def training_labels(views, device, extra=False):
    y = torch.tensor(combinations(), device=device)
    if not views:
        return y
    y = torch.cat((y.repeat_interleave(5, 0), torch.arange(5, device=device).repeat(len(y), 1).flatten()[:, None]), 1)
    if extra:
        variants = torch.cartesian_prod(torch.arange(4, device=device), torch.arange(3, device=device))
        y = torch.cat((y.repeat_interleave(len(variants), 0), variants.repeat(len(y), 1)), 1)
    return y


def batch(data, n, device="cuda", mirror=True, views=False):
    x, y = data[:2]
    ids = torch.randint(len(x), (n,), device=device)
    a = torch.index_select(x, 0, ids).float().mul_(1 / 127.5).sub_(1)
    flip = torch.rand(n, device=device) < 0.5 if mirror else torch.zeros(n, dtype=torch.bool, device=device)
    if mirror:
        a = torch.where(flip[:, None, None, None], a.flip(3), a)
    labels = y[ids]
    if views:
        labels = torch.cat((labels[:, :3], label_view(data[2][ids], flip)[:, None], labels[:, 3:]), 1)
    return a.contiguous(memory_format=torch.channels_last), labels


def panel(x, cols, path, scale=1):
    x = x.detach().float().clamp(-1, 1).mul(127.5).add(127.5).round().byte()
    n, c, h, w = x.shape
    out = x.reshape(n // cols, cols, c, h, w).permute(0, 3, 1, 4, 2)
    img = Image.fromarray(out.reshape(-1, cols*w, c).cpu().numpy())
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    img.save(Path(path))


def samples(nz, device, *, test=False, views=False, extra=False):
    # Snapshots for model selection use ONLY seen combinations. Repeat each
    # input at two different noise vectors. No hand-picked seeds or outputs.
    rng = np.random.default_rng(3721)
    labels = combinations(test)
    y = np.asarray(labels)[rng.permutation(len(labels))[:32]]
    y = torch.tensor(y, device=device, dtype=torch.long).repeat_interleave(2, 0)
    if views:
        v = torch.arange(len(y)//2, device=device).remainder(5).repeat_interleave(2)
        y = torch.cat((y, v[:, None]), 1)
    if extra:
        assert views
        index = torch.arange(len(y)//2, device=device).repeat_interleave(2)
        y = torch.cat((y, torch.stack((index%4, index%3), 1)), 1)
    ids = rng.integers(0, 256, (len(y), nz))
    z = (noise_lut()[ids].to(device).float() - NOISE_ZERO) / NOISE_SCALE
    return z, y
