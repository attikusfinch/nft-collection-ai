"""Bounded offline corpus job. Every completed round is a separate durable receipt."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
from time import monotonic
from datetime import datetime
from config import OUTPUT, THEMES
from generate import sample, path, Renderer, setup
from score import Judge
from curation import Selection, atomic
from inspect_batch import panel
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from gallery import build
from verify import verify
from curate import DUP_THRESHOLD


@contextmanager
def single_writer():
    with (OUTPUT / "writer.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def status(sel, state, exported, start, count):
    summary = sel.summary()
    seconds = monotonic() - start
    now = datetime.now().isoformat(timespec="seconds")
    summary.update(
        state=state,
        pid=os.getpid(),
        updated=now,
        exported=exported,
        session_seconds=round(seconds),
        session_images=sel.tries.total() - count,
    )
    atomic(OUTPUT / "progress.json", summary)
    print(
        now,
        state,
        summary["generated"],
        "drawn",
        summary["accepted"],
        "accepted",
        exported,
        "exported",
        flush=True,
    )


def run(args, worker):
    setup(args.side)
    rounds = OUTPUT / "rounds"
    rounds.mkdir(exist_ok=True)
    plan = OUTPUT / "plan.json"
    settings = dict(
        target=args.target,
        max_rounds=args.limit,
        policy=2,
        duplicate_threshold=DUP_THRESHOLD,
    )
    if plan.exists():
        prior = json.loads(plan.read_text())
        if prior != settings:
            if not (
                getattr(args, "extend", False)
                and prior["target"] < args.target
                and dict(prior, target=args.target) == settings
            ):
                raise ValueError(
                    "Use the original plan to resume, or --extend to increase only the target"
                )
    atomic(plan, settings)
    sel = Selection(args.target)
    receipts = sorted(rounds.glob("*.json"))
    receipt_id = int(receipts[-1].stem) + 1 if receipts else 0
    for f in receipts:
        for s in json.loads(f.read_text()):
            if sample(s["theme"], sel.tries[s["theme"]])["seed"] != s["seed"]:
                raise ValueError(f"Invalid schedule in {f}")
            sel.record(s, replay=True)
    count = sel.tries.total()
    start = monotonic()
    exported = 0
    judge = renderer = None
    state = "running"

    def publish():
        if sel.accepted:
            sel.export(OUTPUT)
            grid = [
                next((s for s in sel.accepted if s["theme"] == t), None) for t in THEMES
            ]
            panel(grid, OUTPUT / "accepted.png", 9)
        return len(sel.accepted)

    if count:
        exported = publish()
    status(sel, state, exported, start, count)
    while True:
        items = [
            sample(t, sel.tries[t])
            for t in THEMES
            if sel.hist[t] < args.target and sel.tries[t] < args.limit
        ]
        if not items:
            state = (
                "complete"
                if len(sel.accepted) == len(THEMES) * args.target
                else "limit"
            )
            break
        if (OUTPUT / "STOP").exists():
            state = "paused"
            break
        if any(not path(s).is_file() or path(s).stat().st_size != 49152 for s in items):
            if renderer is None:
                renderer = Renderer(args.side, args.batch)
            renderer.render(items)
            if (OUTPUT / "STOP").exists():
                state = "paused"
                break
        if judge is None:
            judge = Judge(args.judge)
        # Rendering and CPU scoring are independent. Prefetch only if accepting
        # every pending frame still leaves enough room in that theme's quota.
        if renderer is not None and args.judge == "cpu":
            following = [
                sample(s["theme"], s["round"] + 1)
                for s in items
                if sel.hist[s["theme"]] + 1 < args.target
                and s["round"] + 1 < args.limit
            ]
            pending = worker.submit(lambda: list(judge.score(items)))
            renderer.render(following)
            rows = pending.result()
        else:
            rows = list(judge.score(items))
        for s in rows:
            sel.record(s)
        # Quota increases can resume different themes at different round numbers.
        # Append the entire batch to a new file; never reuse an earlier receipt.
        atomic(rounds / f"{receipt_id:05}.json", rows)
        receipt_id += 1
        if receipt_id == 5 or receipt_id % 10 == 0:
            exported = publish()
        status(sel, state, exported, start, count)
    exported = publish()
    if exported:
        verify()
        build()
    status(sel, state, exported, start, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    plan_path = OUTPUT / "plan.json"
    default_target = (
        json.loads(plan_path.read_text())["target"] if plan_path.exists() else 180
    )
    p.add_argument("--target", type=int, default=default_target)
    p.add_argument(
        "--extend",
        action="store_true",
        help="Increase the per-theme target without replacing previous receipts",
    )
    p.add_argument("--limit", type=int, default=750)
    p.add_argument("--side", type=int, default=320)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--judge", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if not (
        0 < a.target <= a.limit and a.batch > 0 and a.side >= 128 and a.side % 16 == 0
    ):
        p.error("Invalid target, limit, batch or side")
    with single_writer(), ThreadPoolExecutor(1) as worker:
        try:
            run(a, worker)
        except Exception as exc:
            progress = OUTPUT / "progress.json"
            info = json.loads(progress.read_text()) if progress.exists() else {}
            if info.get("pid") == os.getpid():
                info.update(state="failed", error=str(exc))
                atomic(progress, info)
            raise
