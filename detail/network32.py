"""Overlap adjacent 4x4 patches on the 32x32 feature grid."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "portrait"
sys.path.insert(1, str(PREV))
from prepare import Generator, t, D, show, json, base, F  # noqa: E402,F401
from planner import Layer, unfold, shuffle, ste, SPEC, BANKS  # noqa: E402
from model import S  # noqa: E402,F401

SHAPES = (*SPEC, (64, 16))
GROUPS = (*BANKS, 4)


class Detail(Generator):
    def __init__(self):
        super().__init__()
        self.layers.append(Layer(4, 64, 16, True))

    @t.no_grad()
    def adapt(self, teacher):
        self.load_state_dict(teacher.state_dict(), strict=False)
        # A 4x4 frequency basis starts the new layer close to the old decoder.
        # Larger gains for higher frequencies use the 6-bit range for weak edges.
        from scipy.fft import dct

        eye = t.eye(4)
        q = t.tensor(dct(eye.numpy(), axis=0, norm="ortho"), device=D)
        mat = t.kron(q.contiguous(), q.contiguous())
        freq = t.arange(4, device=D)
        gain = (0.235 + 0.34 * (freq[:, None] + freq)).flatten()
        transform = mat * gain[:, None]
        order = t.arange(64, device=D).reshape(2, 4, 2, 4).transpose(1, 2).reshape(-1)
        old = teacher.layers[-1]
        mid, last = self.layers[-2:]
        mid.w.copy_(
            (transform @ old.w[:, order].reshape(4, 4, 16, 64)).reshape(4, 64, 64)
        )
        mid.b.copy_(
            0.5
            + ((old.b[:, order].reshape(4, 4, 16) - 0.5) @ transform.T).reshape(4, 64)
        )
        last.w.zero_()
        last.w[:, :, :16] = mat.T / gain
        last.b.fill_(0.5)
        return self

    def forward(self, z, c):
        x = self.plan(z, c)
        for i, layer in enumerate(self.layers[4:]):
            if i % 2:
                x = x.flip((1, 2))
            side = x.shape[1]
            x = unfold(x)
            x = layer(x.reshape(4, -1, x.shape[-1]), 1, i == 3).reshape(
                -1, side, side, layer.w.shape[1]
            )
            if i == 3:
                x = (
                    x.flip((1, 2))
                    .view(-1, 32, 32, 4, 4)
                    .transpose(2, 3)
                    .reshape(-1, 128, 128)
                )
                return ste(x.clamp(0, 1), 1 / 255, 1)
            x = shuffle(x)
            if i % 2:
                x = x.flip((1, 2))
