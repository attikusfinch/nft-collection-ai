"""Exact nearest RGB image (either orientation) with bounded GPU workspace.

Search every reference, without a learned representation or a shortlist.
Center uint8 on 128. Split full-size dot products into at most 98304
terms per int32 accumulation. Widen to int64 before adding the partial
products and computing squared distances.
"""
import torch


def centered(images, device):
    assert images.dtype == torch.uint8
    return (images.to(device).flatten(1).contiguous() - 128).view(torch.int8)


def norms(rows):
    return torch.cat([r.int().square_().sum(1, dtype=torch.int64)
                      for r in rows.split(128)])


def dot(q, r):
    # CUDA integer GEMM is available for aligned batches. Fall back to
    # doubles (also exact for these small integer sums) on older backends.
    if q.is_cuda and len(q) % 8 == len(r) % 8 == 0 and hasattr(torch, "_int_mm"):
        try:
            limit = 3*128*256
            if q.shape[1] <= limit:
                return torch._int_mm(q, r.T).long()
            x = None
            for a,b in zip(q.split(limit,1),r.split(limit,1)):
                part = torch._int_mm(a.contiguous(),b.contiguous().T).long()
                x = part if x is None else x.add_(part)
            return x
        except (RuntimeError, NotImplementedError):
            pass
    out = torch.zeros((len(q), len(r)), device=q.device, dtype=torch.float64)
    for a, b in zip(q.split(2048, 1), r.split(2048, 1)):
        out.addmm_(a.double(), b.T.double())
    return out.long()


@torch.inference_mode()
def nearest_squared(real, generated, device, refs=4096, queries=512):
    assert len(real) and len(generated)
    assert real.shape[1:] == generated.shape[1:]
    assert 0 < real[0].numel() <= 3 * 256 * 256
    assert real.dtype == generated.dtype == torch.uint8
    # Keep the training collection on the host. At 128px a tile of
    # 4096 examples costs 192 MiB vs. 3.94 GiB for all 21504 as floats.
    best = torch.full((len(generated),), 1 << 40, dtype=torch.long, device=device)
    for block in real.split(refs):
        r = centered(block, device)
        rr = norms(r)
        for images, current in zip(generated.split(queries), best.split(queries)):
            q = centered(images, device)
            qq = norms(q)
            flip = q.reshape(images.shape).flip(3).flatten(1)
            for view in (q, flip):
                distance = dot(view, r).mul_(-2).add_(rr)
                current.copy_(torch.minimum(current, distance.amin(1) + qq))
        del r
    assert int(best.min()) >= 0 and int(best.max()) <= 65025 * real[0].numel()
    return best


def nearest_rmse(real, generated, device):
    distances = nearest_squared(real, generated, device)
    return (distances.double() / real[0].numel()).sqrt()
