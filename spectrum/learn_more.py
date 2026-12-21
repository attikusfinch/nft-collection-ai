"""Re-use the Portrait QAT and Focus residual trainers with disjoint inputs."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "focus"))


def train(branch):
    import prepare

    assert prepare.HERE == ROOT
    for script, args in [
        ("fit.py", (branch, 6500, "stable")),
        ("refine.py", (branch, 1600)),
    ]:
        job = runpy.run_path(str(ROOT.parent / "portrait" / script))
        assert job["HERE"] == ROOT
        job["run"](*args)


def finish():
    import face
    from integer import export

    face.HERE = face.PREV = ROOT
    export(ROOT / "netref1.pt", ROOT / "model.bin", psi=1.25, first=ROOT / "netref0.pt")
    assert (ROOT / "model.bin").read_bytes()[:2272] == (
        ROOT.parent / "focus/model.bin"
    ).read_bytes()[:2272]
    job = runpy.run_path(str(ROOT.parent / "focus/restore.py"))
    assert job["HERE"] == job["PREV"] == ROOT
    job["run"]()


if __name__ == "__main__":
    if sys.argv[1] == "finish":
        finish()
    else:
        train(int(sys.argv[1]))
