"""Draw the trait pictures and the first kitten of the studio with the real model.

python diffusion/demo/traits.py   (needs Node.js, Pillow and NumPy)
"""
import json, os, subprocess
import numpy as np
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
SIZES = [4, 12, 8, 5, 8, 2]
CELL = 128
# Crops that show the trait itself: coat, headwear, setting, view, neckwear, style.
CROPS = [(12, 14, 116, 118), (14, 0, 114, 100), (0, 0, 128, 128), (8, 4, 120, 116), (18, 18, 128, 128), (8, 4, 120, 116)]
SEEDS = {(1, 3): 103, (2, 5): 101}
FIRST = ([2, 2, 2, 0, 4, 0], 3034)  # keep in step with app.js

jobs = []
for g, n in enumerate(SIZES):
    for v in range(n):
        traits = [2, 0, 4, 0, 0, 0]
        traits[g] = v
        jobs.append((traits, SEEDS.get((g, v), 104)))
jobs.append(FIRST)
node = """
const S=require('./diffusion/tvm/infer.js'),b=require('fs').readFileSync('diffusion/model/scd3.bin');
const m=S.readModel(b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
(async()=>{for(const [t,s] of JSON.parse(process.argv[1]))process.stdout.write(Buffer.from(await S.infer(m,t,BigInt(s))));})();
"""
raw = subprocess.run(['node', '-e', node, json.dumps(jobs)], cwd=os.path.join(here, '../..'), check=True, stdout=subprocess.PIPE).stdout
pictures = [Image.fromarray(a) for a in np.frombuffer(raw, np.uint8).reshape(-1, 128, 128, 3)]
pictures.pop().save(os.path.join(here, 'assets/first.png'), optimize=True)
sheet = Image.new('RGB', (CELL * max(SIZES), CELL * len(SIZES)), 'white')
at = iter(pictures)
for g, n in enumerate(SIZES):
    for v in range(n):
        sheet.paste(next(at).crop(CROPS[g]).resize((CELL, CELL), Image.LANCZOS), (v * CELL, g * CELL))
sheet.save(os.path.join(here, 'assets/traits.webp'), quality=84, method=6)
print('first.png and traits.webp ready')
