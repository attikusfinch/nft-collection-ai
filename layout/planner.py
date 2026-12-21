"""Scene-specific composition planner feeding the frozen Direct decoder."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "direct"
sys.path.insert(1, str(PREV))
from model import (  # noqa: E402
    D as D,
    Layer,
    Generator as Direct,
    SPEC as OLD_SPEC,
    ste,
    unfold,
    shuffle,
    t,
)

SPEC = [*OLD_SPEC[:2], (128, 128), (256, 1024), *OLD_SPEC[3:]]
BANKS = (1, 1, 4, 4, 4, 4, 4)


class Generator(Direct):
    def __init__(self):
        super().__init__()
        self.layers.insert(2, Layer(4, 128, 128, True))
        self.layers[3] = Layer(4, 256, 1024, True)

    @t.no_grad()
    def initialize(self):
        net = Direct()
        net.load_state_dict(t.load(PREV / "clean.pt", weights_only=True))
        self.emb.copy_(net.emb)
        for i in (0, 1, 3, 4, 5):
            self.layers[i + (i >= 3)].load_state_dict(net.layers[i].state_dict())
        self.layers[2].b.fill_(0.5)
        self.layers[3].w[:, :, :128].copy_(net.layers[2].w)
        self.layers[3].w[:, :, 128:].zero_()
        self.layers[3].b.copy_(net.layers[2].b)
        self.requires_grad_(False)
        self.layers[2:4].requires_grad_(True)
        return self

    def plan(self, z, c):
        # Balanced batches contain one contiguous slice per decoder bank.
        x = ste(t.cat([z, self.cond(c)], 1), 1 / 63, 1)
        x = self.layers[1](self.layers[0](x, 1), 1).reshape(4, -1, 128)
        pose = self.layers[2](x, 1)
        return self.layers[3](t.cat([x, pose], -1), 1).reshape(-1, 4, 4, 64)

    def forward(self, z, c):
        x = self.plan(z, c)
        for i, layer in enumerate(self.layers[4:]):
            if i == 1:
                x = x.flip((1, 2))
            side = x.shape[1]
            x = unfold(x)
            x = layer(x.reshape(4, -1, x.shape[-1]), 1, i == 2).reshape(
                -1, side, side, layer.w.shape[1]
            )
            if i == 2:
                return ste(
                    x.view(-1, 16, 16, 8, 8)
                    .transpose(2, 3)
                    .reshape(-1, 128, 128)
                    .clamp(0, 1),
                    1 / 255,
                    1,
                )
            x = shuffle(x)
            if i == 1:
                x = x.flip((1, 2))
