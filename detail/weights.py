"""Export and run the two eight-layer networks with exact TVM rounding."""

from network32 import HERE, PREV, t, Detail, SHAPES, GROUPS
from integer import Integer, write_layers
from statistics import NormalDist


def lookup(gain):
    return bytes(
        min(
            63,
            max(
                0, round(63 * (0.5 + gain * NormalDist().inv_cdf((i + 0.5) / 256) / 6))
            ),
        )
        for i in range(256)
    )


class Integer32(Integer):
    shapes = SHAPES
    banks = GROUPS


@t.no_grad()
def export(root=HERE, tag="net"):
    data = lookup(1.25) + (PREV / "model.bin").read_bytes()[256:2272]
    with (root / "model.bin").open("wb") as f:
        f.write(data)
        for mode in [0, 1]:
            net = Detail()
            net.load_state_dict(t.load(root / f"{tag}{mode}.pt", weights_only=True))
            assert data[256:] == (net.emb * 63).round().byte().cpu().numpy().tobytes()
            write_layers(f, net)


if __name__ == "__main__":
    export()
