"""Check that the exported file, run by the reference reader, equals the trained network byte for byte."""
import argparse, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fusion"))
from export import chain_noise, density, export, harden, prune
from student import Sampler
from layers import SIZES

JS = """const {readModel,infer}=require(process.argv[2]);const fs=require('fs');
(async()=>{const m=readModel(fs.readFileSync(process.argv[3])),j=JSON.parse(process.argv[4]);const out=[];
for(const [t,s] of j)out.push(Buffer.from(await infer(m,t,BigInt(s))));fs.writeFileSync(process.argv[5],Buffer.concat(out));})().catch(e=>{console.error(e);process.exit(1)});"""


@torch.no_grad()
def compare(net, path, count=12, seed=4):
    rng = np.random.default_rng(seed)
    jobs, eps, y = [], [], []
    for _ in range(count):
        s = int(rng.integers(0, 2**63))*2 + int(rng.integers(2)); t = [int(rng.integers(n)) for n in (4, 12, 8, 5, 8, 2)]
        jobs.append([t, str(s)]); y.append([4*t[0] + (s >> 62), *t[1:]]); eps.append(chain_noise(s, 0, net.c))
    dev = next(net.parameters()).device
    a = net(torch.tensor(y, device=dev), torch.tensor(np.stack(eps), device=dev)).permute(0, 2, 3, 1).round().byte().cpu().numpy()
    import json
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/"run.cjs").write_text(JS)
        subprocess.run(["node", str(Path(d)/"run.cjs"), str(HERE/"tvm/infer.js"), str(path), json.dumps(jobs), str(Path(d)/"out")], check=True)
        b = np.frombuffer((Path(d)/"out").read_bytes(), np.uint8).reshape(a.shape)
    return int((a != b).sum()), a


def load(path, device="cpu"):
    s = torch.load(path, map_location=device, weights_only=True); c, A = s["ae"], s["args"]
    net = Sampler(c["c"], c["a"], c["b"], A["schedule"], *(c.get(k, 0) for k in ("pre", "mid", "flat", "repeat", "fine")), h=A["h"], u=A["u"]).to(device)
    net.load_state_dict(s["net"])
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("--out"); p.add_argument("--count", type=int, default=12); a = p.parse_args()
    net = load(a.checkpoint); q = harden(net); out = Path(a.out or Path(a.checkpoint).with_suffix(".bin"))
    print("density", density(net, q), "bytes", export(net, q, out))
    wrong, x = compare(net, out, a.count)
    print("different values", wrong, "of", x.size)
