"""Render 960 test cases independently in PyTorch."""

from rank import ROOT, Focus, t, read
from face import predict


@t.no_grad()
def export():
    keys = read(ROOT.parent / "spectrum/keys.json")
    x = predict(Focus(ROOT / "model.bin"), keys)
    assert tuple(x.shape) == (960, 128, 128)
    x.byte().cpu().numpy().tofile(ROOT / "sandbox/expected.bin")


if __name__ == "__main__":
    export()
