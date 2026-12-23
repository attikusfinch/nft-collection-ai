"""Teacher samples for a TVM-native student. Exclude mint and test seeds from fitting."""
from pathlib import Path
import json
from contextlib import nullcontext
import argparse
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE.parent / "tmp" / "student"
TRAIN, TEST = 256, 12


def inputs():
    rng = np.random.default_rng(9182714)
    queue = json.loads((ROOT / "prism" / "queue.json").read_text())
    plan = []
    for o, row in enumerate(queue):
        theme = o + 3 if o >= 15 else o
        for slot in range(16):
            reserved = [s for s in row if s >> 15 == slot]
            assert len(reserved) == 4
            seeds = rng.choice(32768, TRAIN + TEST + 4, replace=False) + (slot << 15)
            seeds = [int(i) for i in seeds if i not in reserved][:TRAIN + TEST]
            plan.append([(theme, s) for s in seeds + reserved])
    return np.asarray(plan, dtype=np.int32)


def data(mode="r"):
    shape = (960, TRAIN + TEST + 4, 128, 128)
    return np.memmap(CACHE / "teacher.bin", mode=mode, dtype="u1", shape=shape)


def sample(check, device):
    from teacher import Prism

    CACHE.mkdir(exist_ok=True, parents=True)
    net = Prism(device)
    plan = inputs()
    if check:
        np.testing.assert_array_equal(np.load(CACHE/"inputs.npy"), plan)
    expected = data() if check else None
    pending = CACHE/"teacher.tmp"
    checksum = hashlib.sha256()
    try:
        with (nullcontext() if check else pending.open("wb")) as f:
            for i, ids in enumerate(plan):
                raw = net.render(ids)
                assert raw.shape == (TRAIN+TEST+4, 128, 128)
                if check:
                    np.testing.assert_array_equal(raw, expected[i])
                else:
                    raw.tofile(f)
                checksum.update(raw)
                if (i+1) % 64 == 0:
                    print("teacher", i+1, "of", len(plan), flush=True)
        digest = checksum.hexdigest()
        expected_digest = json.loads((HERE.parent/"fixtures.json").read_text())["teacher"]
        assert digest == expected_digest
        if not check:
            pending.replace(CACHE/"teacher.bin")
            np.save(CACHE/"inputs.npy", plan)
        print("Verified" if check else "Generated", len(plan)*plan.shape[1], "frames", digest)
    finally:
        if not check:
            pending.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = p.parse_args()
    sample(args.check, args.device)
