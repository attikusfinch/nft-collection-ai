"""Train two Spectrum-compatible banks without altering any older checkpoints."""

from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "focus"))


def run(bank, stage):
    import prepare

    dest = ROOT / bank
    prepare.HERE = dest
    prepare.base.pool = prepare.training_pool
    if stage == "finish":
        import face
        from integer import export

        face.HERE = face.PREV = dest
        assert face.base.pool is prepare.training_pool
        export(
            dest / "netref1.pt", dest / "model.bin", psi=1.25, first=dest / "netref0.pt"
        )
        job = runpy.run_path(str(ROOT.parent / "focus/restore.py"))
        assert job["HERE"] == job["PREV"] == dest
        job["run"]()
        return
    branch = int(stage[-1])
    if stage.startswith("fit"):
        job = runpy.run_path(str(ROOT.parent / "portrait/fit.py"))
        assert job["HERE"] == dest
        job["run"](
            branch,
            7200,
            "stable",
            decoder=prepare.t.load(ROOT / "decoder.pt", weights_only=True),
        )
    else:
        job = runpy.run_path(str(ROOT.parent / "portrait/refine.py"))
        assert job["HERE"] == dest
        job["run"](branch, 1600, spread_weight=0.10)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for bank in ("a", "b"):
            for step in ("fit0", "ref0", "fit1", "ref1", "finish"):
                print(bank, step, flush=True)
                subprocess.run([sys.executable, "-u", __file__, bank, step], check=True)
    else:
        run(*sys.argv[1:])
