"""Check exact RGB uniqueness over the entire compact decoder input space.

Every equal pair of images must have equal samples at the same 64 positions.
A distinct fingerprint proves inequality. A repeated fingerprint triggers
byte-for-byte RGB comparison of the complete frames in the JS reference.
The fast path is integer NumPy running on the exported weights, not TVM.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = HERE.parent / "tmp"
SIZE = 32768
THEMES = [t for t in range(63) if t // 3 != 5]
# Stride is deliberately not a multiple of the 4x4 tile size. Include each
# phase of the transform. These same positions are used for EVERY image.
Y, X = np.indices((8, 8))
Y, X = (Y*16+5+X % 4).flatten(), (X*16+4+Y % 4).flatten()
SITES = (Y//4)*32 + X//4
assert len(np.unique(SITES)) == 64
COEF = np.random.default_rng(201277).bit_generator.random_raw(64) | np.uint64(1)
JS = r"""
const fs = require('node:fs');
const s = require('./student/model.cjs');
const {light,verifyInputs} = require('./edition.cjs');
const {once} = require('node:events');
verifyInputs();
async function run() {
  const {ids,sample} = JSON.parse(fs.readFileSync(0,'utf8'));
  for(const [t,seed] of ids){
    const raw=s.render(t,seed), row=s.palettes[t], at=768*light(seed);
    const out=Buffer.alloc(6*sample.length);
    for(const [i,idx] of sample.entries())for(let j=0;j<3;j++){
      const p=raw[idx];
      out[3*i+j]=row[at+3*p+j];
      out[3*(i+sample.length)+j]=row[at+3*(p===191?192:p)+j];
    }
    if(!process.stdout.write(out))await once(process.stdout,'drain');
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
"""


def reference(ids, positions):
    src = json.dumps(dict(ids=ids, sample=positions)).encode()
    b = subprocess.run(["node", "-e", JS], cwd=HERE.parent, input=src,
                       stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(b, "u1").reshape(len(ids), 2, len(positions), 3)


def noise():
    q = np.fromfile(ROOT/"prism"/"a"/"model.bin", "u1", count=256).astype("i2")-32
    r = np.arange(65536, dtype="i8")
    fields = []
    for i in range(9):
        r = (r*1664525+1013904223) & 0xffffffff
        if i >= 2:
            fields.append(q[r >> 24])
    z = np.stack(fields, -1).reshape(2, SIZE, 7)
    assert all(len(np.unique(a, axis=0)) == SIZE for a in z)
    return z


def unpack(buf):
    # Independent scalar transform at the sample coordinates. DC depends on
    # the low 15 seed bits. AC depends only on the conditional embedding.
    data = np.frombuffer(buf, "u1", offset=114688).reshape(960, 1024, 6)
    lo, hi, a, b, c, d = data[:, SITES].astype("i2").transpose(2, 0, 1)
    word = lo + (hi << 8)
    assert word.min() >= 0
    x, y = (a & 31)-16, (b & 31)-16
    px, py = 2*x+x//2+(a >> 5)-4, 2*y+y//2+(b >> 5)-4
    u, v = (d >> 5)-4, (word >> 13)-2
    xx, yy, e = (c & 15)-8, (c >> 4)-8, (d & 31)-16
    i, j = X % 4, Y % 4
    q, l = np.array([1, -1, -1, 1]), np.array([2, 1, -1, -2])
    a = np.where(q[i] > 0, px, x)*np.sign(l[i])
    b = np.where(q[j] > 0, py, y)*np.sign(l[j])
    ac = a+b+xx*q[i]+yy*q[j]+u*l[j]*q[i]+v*q[j]*l[i]+(e*abs(l[i]*l[j])//2)*np.sign(l[i]*l[j])
    return ((word & 511) << 4)+(ac.astype("i2") << 5), (word >> 9) & 15


def colors():
    palettes = json.loads((ROOT/"prism"/"palettes.json").read_text())
    levels = (2*np.arange(256)-128).clip(0, 255)
    modes = np.stack((levels, np.where(levels == 254, 255, levels)))
    rgb = np.array([palettes[k] for k in THEMES], "u8").reshape(60, 4, 256, 3)
    rgb = rgb @ np.array([65536, 256, 1], "u8")
    return rgb[:, :, modes].transpose(0, 2, 1, 3).reshape(60, 2, 1024)


def id_of(index):
    return THEMES[index >> 19], index & 524287


def distinct(h, fmt):
    # Sorting in place on the copy avoids an int64 argsort of all inputs.
    ordered = h.copy()
    ordered.sort()
    repeated = np.flatnonzero(ordered[1:] == ordered[:-1])
    values = np.unique(ordered[repeated])
    del ordered
    duplicates = 0
    for key in values:
        ids = [id_of(int(i)) for i in np.flatnonzero(h == key)]
        rgb = reference(ids, list(range(16384)))[:, fmt]
        duplicates += len(ids) - len({frame.tobytes() for frame in rgb})
    return dict(uniqueRGB=len(h)-duplicates, repeatedSignatures=len(values),
                fullFrameGroupsChecked=len(values), duplicates=duplicates)


def census():
    raw = (HERE/"student.bin").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == json.loads((HERE.parent/"fixtures.json").read_text())["studentModel"]
    w = np.frombuffer(raw, "i1", count=114688).reshape(16, 7, 1024)[:, :, SITES].astype("i2")
    assert np.abs(w).sum(axis=1).max()*32 < 16384
    bias, gain = unpack(raw)
    z, lut = noise(), colors()
    low = np.arange(SIZE, dtype="i4")
    light = ((low ^ (low >> 7) ^ (low >> 14)) & 3).astype("i2") << 8
    eligible = json.loads((ROOT/"prism"/"queue.json").read_text())
    ids = [(t, s) for t, row in zip(THEMES, eligible) for s in row]
    ids += [(t, s) for t in THEMES for s in (0, 1, 32767, 32768, 262143, 262144, 524287)]
    ref = reference(ids, (Y*128+X).tolist()).astype("u8") @ np.array([65536, 256, 1], "u8")
    checks = [[] for _ in range(960)]
    for k, (t, s) in enumerate(ids):
        checks[16*THEMES.index(t)+(s >> 15)].append((s & 32767, k))
    # A temporary disk-backed array keeps committed host RAM low on Windows.
    backing = tempfile.TemporaryFile()
    hashes = np.memmap(backing, "u8", mode="w+", shape=(2, 960, SIZE))
    for bank in range(16):
        v = (128+(z[bank//8] @ w[bank]+8)//16).clip(0, 255)
        for pos in range(960):
            if bank != 8*(pos % 2)+4*((pos//8) % 2)+pos//240:
                continue
            pix = (bias[pos]+v*gain[pos]) >> 5
            assert pix.min() >= 0 and pix.max() <= 255
            pix += (light ^ (512*(pos % 2)))[:, None]
            seeds, ix = zip(*checks[pos])
            for fmt in range(2):
                rgb = lut[pos//16, fmt][pix]
                np.testing.assert_array_equal(rgb[list(seeds)], ref[list(ix), fmt])
                hashes[fmt, pos] = rgb @ COEF
        print("bank", bank+1, "of 16", flush=True)
    result = dict(model=digest, inputs=960*SIZE, coordinates=len(X), checkedAgainstJS=len(ids),
                  latentPerBank=SIZE, png=distinct(hashes[0].ravel(), 0),
                  gif=distinct(hashes[1].ravel(), 1))
    del hashes
    backing.close()
    print(json.dumps(result, indent=2))
    TMP.mkdir(exist_ok=True)
    (TMP/"diversity.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    census()
