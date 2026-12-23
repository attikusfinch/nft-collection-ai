"""Decode every edition image with Pillow, verify PNG CRCs and quantify RGB error."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import subprocess

from PIL import Image, features
import numpy as np

TURBO = Path(__file__).resolve().parents[1]
NODE = r"""
const orig = require('./edition.cjs');
const compact = require('./student/model.cjs');
const delta = require('./delta/model.cjs');
const {light} = require('./edition.cjs');
const gif = require('./student/gif.cjs');
const webp = require('./webp.cjs');
const {queue,themeId} = require('./weights.cjs');
const {once} = require('node:events');
async function run(){
  for(const [o,row] of queue.entries())for(const seed of row){
    const t=themeId(o);
    for(const data of [orig.oracle(t,seed),compact.oracle(t,seed),gif.oracle(t,seed),
                       webp.oracle(t,seed,false),webp.oracle(t,seed,true),delta.oracle(t,seed)]){
      const size=Buffer.alloc(4);
      size.writeUInt32BE(data.length);
      if(!process.stdout.write(Buffer.concat([size,data])))await once(process.stdout,'drain');
    }
    const idx=delta.render(t,seed), row=delta.palettes[t], offset=768*light(seed);
    const rgb=Buffer.alloc(16384*3);
    for(let i=0;i<idx.length;i++)for(let c=0;c<3;c++)rgb[3*i+c]=row[offset+3*idx[i]+c];
    if(!process.stdout.write(rgb))await once(process.stdout,'drain');
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
"""


def decode(buf, expected):
    with Image.open(BytesIO(buf)) as im:
        assert im.format == expected and im.size == (128, 128)
        assert im.n_frames == 1
        im.verify()
    with Image.open(BytesIO(buf)) as im:
        return np.array(im.convert("RGB"), dtype="i2")


def all_indices():
    # Include even the colours missed by the 3,840 chosen images. We can
    # check every possible byte in every palette without sampling a seed.
    js = r"""
    const {header} = require('./webp.cjs');
    const {themeId} = require('./weights.cjs');
    for(const table of [require('../prism/palettes.json'), require('./student/model.cjs').palettes])
      for(let i=0;i<60;i++)for(let l=0;l<4;l++){
        const lut=Buffer.from(table[themeId(i)].slice(l*768,l*768+768));
        process.stdout.write(Buffer.concat([header(lut),lut]));
      }
    """
    raw = subprocess.check_output(["node", "-e", js], cwd=TURBO)
    ramp = bytes(range(256))*64
    assert len(raw) == 480*(858+768)
    for k in range(0, len(raw), 858+768):
        decoded = decode(raw[k:k+858]+ramp, "WEBP")
        assert decoded.astype("u1").tobytes() == raw[k+858:k+858+768]*64
    return 480


def delta_indices():
    # The first two rows must agree at their four leftmost samples, and
    # the predictor must stay in [0,255]. A two-level ramp satisfies both.
    js = r"""
    const {codec} = require('./delta/codec.cjs');
    const {model,palettes} = require('./delta/model.cjs');
    const {image} = codec(model.lengths);
    const {themeId} = require('./weights.cjs');
    const idx=Uint8Array.from({length:16384},(_,i)=>(i&127)+(i>=256?128:0));
    for(let i=0;i<60;i++)for(let l=0;l<4;l++){
      const lut=Buffer.from(palettes[themeId(i)].slice(l*768,l*768+768));
      const pic=image(idx,lut), size=Buffer.alloc(4);
      size.writeUInt32BE(pic.length);
      process.stdout.write(Buffer.concat([size,pic,lut]));
    }
    """
    raw = BytesIO(subprocess.check_output(["node", "-e", js], cwd=TURBO))
    for _ in range(240):
        size = int.from_bytes(raw.read(4), "big")
        rgb = decode(raw.read(size), "WEBP").astype("u1")
        lut = np.frombuffer(raw.read(768), "u1").reshape(2, 128, 3)
        assert np.all(rgb[:2] == lut[0]) and np.all(rgb[2:] == lut[1])
    assert raw.read() == b""
    return 240


def audit():
    assert features.check("webp"), "Install Pillow with WebP support"
    tables = all_indices()
    delta_tables = delta_indices()
    refs = json.loads((TURBO / "fixtures.json").read_text())
    keys = ("originalPng", "studentPng", "studentGif", "originalWebp", "studentWebp", "deltaWebp")
    unique = [set() for _ in keys]
    hashes = [hashlib.sha256() for _ in keys]
    absolute = np.zeros(4, dtype="i8")
    squared = np.zeros(4, dtype="i8")
    maxima = np.zeros(4, dtype="i8")
    count = 3840
    with subprocess.Popen(["node", "-e", NODE], cwd=TURBO, stdout=subprocess.PIPE) as proc:
        try:
            for _ in range(count):
                images = []
                for j, fmt in enumerate(("PNG", "PNG", "GIF", "WEBP", "WEBP", "WEBP")):
                    n = int.from_bytes(proc.stdout.read(4), "big")
                    assert 0 < n <= 18000
                    buf = proc.stdout.read(n)
                    assert len(buf) == n
                    hashes[j].update(buf)
                    image = decode(buf, fmt)
                    unique[j].add(hashlib.sha256(image.astype("u1").tobytes()).digest())
                    images.append(image)
                np.testing.assert_array_equal(images[0], images[3])
                np.testing.assert_array_equal(images[1], images[4])
                raw = np.frombuffer(proc.stdout.read(16384 * 3), "u1").reshape(128, 128, 3)
                np.testing.assert_array_equal(images[5], raw)
                for i, (a, b) in enumerate(((0, 1), (0, 2), (1, 2), (0, 5))):
                    err = np.abs(images[a] - images[b]).astype("i4")
                    absolute[i] += err.sum()
                    squared[i] += np.square(err).sum()
                    maxima[i] = max(maxima[i], err.max())
            assert proc.stdout.read(1) == b""
            assert proc.wait() == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
    for i, k in enumerate(keys):
        assert hashes[i].hexdigest() == refs[k]
        assert len(unique[i]) == count
    n = count * 128 * 128 * 3
    results = dict(count=count, webpPalettes=tables, webpMatchesPng=2*count,
                   deltaPalettes=delta_tables, deltaMatchesIndices=count,
                   uniqueRGB={k: len(unique[i]) for i, k in enumerate(keys)},
                   sha256={k: h.hexdigest() for k, h in zip(keys, hashes)})
    for i, case in enumerate(("prismToStudent", "prismToGif", "studentToGif", "prismToDelta")):
        results[case] = dict(mae=round(absolute[i]/n, 6), max=int(maxima[i]),
                             psnr=round(10*np.log10(255**2*n/squared[i]), 6))
    print(json.dumps(results, indent=2))
    (TURBO / "tmp").mkdir(exist_ok=True)
    (TURBO / "tmp" / "decoded.json").write_text(json.dumps(results, indent=2)+"\n")
    return results


if __name__ == "__main__":
    audit()
