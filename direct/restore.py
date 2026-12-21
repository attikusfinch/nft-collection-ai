"""Offline restoration teacher. Corrupt and restore held-in 128x128 luminance patches."""

from model import ROOT, D, t, base, training_data, nn, levels
import torch.nn.functional as F
import time


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.25 * self.block(x)


class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(4, 48, 3, padding=1),
            *[Residual() for _ in range(5)],
            nn.Conv2d(48, 4, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return (x + self.net(x[:, None])[:, 0]).clamp(-1, 1)


def run():
    t.manual_seed(41)
    t.backends.cudnn.allow_tf32 = True
    x = training_data()[0]
    codec = base.Codec().to(D)
    codec.load_state_dict(t.load("codec.pt", weights_only=True))
    codec.requires_grad_(False)
    model = Restore().to(D, memory_format=t.channels_last)
    opt = t.optim.AdamW(model.parameters(), lr=0.0007, fused=True)
    n = 32
    steps = 2600
    start = time.time()
    for i in range(steps):
        with t.no_grad():
            j = t.randint(len(x), (n,), device=D)
            row, col = t.randint(65, (2, n, 1, 1), device=D)
            r = t.arange(64, device=D)
            y = x[j[:, None, None], row + r[:, None], col + r]
            if i % 2:
                y = y.flip(2)
            p = F.avg_pool2d(
                y[:, None], 3, stride=1, padding=1, count_include_pad=False
            )[:, 0]
            v = t.lerp(y, p, t.rand(n, 1, 1, device=D) * 0.7)
            tiles = v.view(n, 16, 4, 16, 4).transpose(2, 3).reshape(n, 256, 16)
            code = codec.encode(tiles)
            strength = t.rand(n, 1, 1, device=D)
            # Simulate inaccurate slopes, brightness noise and 2x2 phase bias.
            code[:, :, 1:] = 0.5 + (code[:, :, 1:] - 0.5) * (1 - 0.65 * strength)
            code += (
                strength
                * t.randn_like(code)
                * code.new_tensor([0.052, 0.09, 0.09, 0.065])
            )
            q = (code.clamp(0, 1) * levels).round() / levels
            low = (
                codec.decode(q).view(n, 16, 16, 4, 4).transpose(2, 3).reshape(n, 64, 64)
            )
            low += t.randn(n, 8, 8, device=D).repeat(1, 8, 8) * strength * 0.055
        with t.autocast("cuda", dtype=t.bfloat16):
            out = model(low)
        err = out - y
        loss = err.abs().mean() + 0.22 * (
            err.diff(dim=1).abs().mean() + err.diff(dim=2).abs().mean()
        )
        opt.param_groups[0]["lr"] = 0.00065 * (1 - i / steps) + 0.00003
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 500 == 0 or i + 1 == steps:
            print(
                i + 1,
                round(time.time() - start, 1),
                float((low - y).abs().mean()),
                float(err.detach().abs().mean()),
                flush=True,
            )
            t.save(model.state_dict(), ROOT / "restore.pt")


if __name__ == "__main__":
    run()
