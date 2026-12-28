"""Contact sheets of the exact network output for checking by eye."""
import argparse, sys
from pathlib import Path
import torch
from verify import load
from export import harden
from ae import sheet
from student import chain_noise
from layers import SIZES
p = argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("--out"); p.add_argument("--float", action="store_true"); p.add_argument("--seed", type=int, default=1); a = p.parse_args()
torch.manual_seed(a.seed); net = load(a.checkpoint, "cuda"); out = Path(a.out or Path(a.checkpoint).parent)
if not a.float: harden(net)
def words(n, **fix):
    y = torch.stack([torch.randint(k, (n,), device="cuda") for k in SIZES], 1)
    for k, v in fix.items(): y[:, int(k[1])] = torch.as_tensor(v, device="cuda")
    return y
@torch.no_grad()
def draw(y, name, cols=8):
    e = chain_noise((len(y), net.c, 8, 8), "cuda"); sheet(list(net(y, e).split(cols)), out/name)
draw(words(64), "qa-random.png")
draw(words(64, t1=2, t3=torch.tensor([1, 2]).repeat(32)), "qa-glasses-side.png")
draw(words(96, t1=torch.arange(12).repeat_interleave(8), t3=(torch.arange(96) % 8) % 5), "qa-hats.png")
draw(words(64, t2=torch.arange(8).repeat_interleave(8)), "qa-worlds.png")
draw(words(64, t4=torch.arange(8).repeat_interleave(8)), "qa-necks.png")
y = words(8).repeat_interleave(8, 0); draw(y, "qa-seeds.png")
