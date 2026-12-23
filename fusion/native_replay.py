"""Optional native preflight for crosscheck.cjs. No downloads.

Keep the serialized collection state in the official transaction emulator
between consecutive W5 orders. A stock @ton/sandbox worker independently
executes every message from the same input and compares the full results.
"""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import sys

# Official ton-blockchain/ton v2026.12 release assets. Require the caller
# to explicitly supply a verified library for the current system.
RELEASE = "0488cdb7cd63d23a7b06df1d0ff009195c5f335d"
DIGESTS = {
    "13cdbc21ee32114b3a3feb8ba90b0f802bb1f80d4c033f4efe3274b0f87172f8",
    "2b9a43c9d03e844ebb59e1049c202b895aba15428f303cbf117b5a48d5d90807",
    "72f5441146859699309fdc50fb4be262ef84c0e055c3a1424241e72a93a6933b",
    "2465ece132d653305bdc516ea2092c6737934ca59af08ab8799c0488b0c5b6aa",
}


def run(filename):
    path = Path(filename).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() not in DIGESTS:
        raise ValueError("Expected the pinned v2026.12 libemulator")
    lib = c.CDLL(str(path))

    def declare(name, output, *types):
        fn = getattr(lib, name)
        fn.restype = output
        fn.argtypes = types
        return fn

    ptr, string, boolean = c.c_void_p, c.c_char_p, c.c_bool
    create = declare("transaction_emulator_create", ptr, string, c.c_int)
    destroy = declare("transaction_emulator_destroy", None, ptr)
    free = declare("string_destroy", None, ptr)
    level = declare("emulator_set_verbosity_level", boolean, c.c_int)
    version = declare("emulator_version", ptr)
    set_time = declare("transaction_emulator_set_unixtime", boolean, ptr, c.c_uint32)
    set_lt = declare("transaction_emulator_set_lt", boolean, ptr, c.c_uint64)
    set_seed = declare("transaction_emulator_set_rand_seed", boolean, ptr, string)
    set_ignore = declare("transaction_emulator_set_ignore_chksig", boolean, ptr, boolean)
    emulate = declare("transaction_emulator_emulate_transaction", ptr, ptr, string, string)

    def result(handle):
        if not handle:
            raise RuntimeError("Transaction emulator did not return a result")
        try:
            return json.loads(c.string_at(handle))
        finally:
            free(handle)

    level(0)
    revision = result(version())["emulatorLibCommitHash"]
    if revision != RELEASE:
        raise RuntimeError("Unexpected emulator version")
    first = json.loads(sys.stdin.buffer.readline())
    engine = create(first["config"].encode(), 0)
    if not engine:
        raise RuntimeError("Could not initialize the emulator")
    try:
        if not set_ignore(engine, False):
            raise RuntimeError("Signature checks must remain enabled")
        seed = first["random"].encode()
        now = first["now"]
        shard = first["shard"].encode()
        print(json.dumps({"revision": revision}), flush=True)
        for line in sys.stdin.buffer:
            args = json.loads(line)
            if "state" in args:
                # The base64 BOC may be several MB. One transfer per group.
                sys.stdout.buffer.write(shard + b"\n")
                sys.stdout.buffer.flush()
                continue
            if not (set_seed(engine, seed) and set_lt(engine, int(args["lt"])) and set_time(engine, now)):
                raise RuntimeError("Unable to set block parameters")
            r = result(emulate(engine, shard, args["message"].encode()))
            if not r["success"]:
                raise RuntimeError(r.get("error","Native transaction failed"))
            shard = r["shard_account"].encode()
            print(r["transaction"], flush=True)
    finally:
        destroy(engine)


if __name__ == "__main__":
    run(sys.argv[1])
