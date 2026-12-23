"""Repeat Prism's fixed-order composition metric using the shipped decoders.

NumPy reproduces training/dataset.py phi and variety/benchmark.py distances
on CPU. The first list of 48 is one round of 16 per coat. That list and the
order are fixed for comparison; the contract shuffles within each quartet.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TURBO = ROOT / "turbo"
JS = r"""
const {banks,reference}=require('./weights.cjs');
const fs=require('node:fs'),{once}=require('node:events');
const student=require('./student/model.cjs');
const delta=require('./delta/model.cjs');
const {display}=require('./delta/infer.cjs');
require('./edition.cjs').verifyInputs();
async function dump(){
  for(const [theme,seed] of JSON.parse(fs.readFileSync(0,'utf8'))){
    const a=reference(banks[seed>>>15&1].bytes,theme,seed);
    const b=student.render(theme,seed).map(student.display);
    const c=delta.render(theme,seed).map(v=>display(delta.model.scale,v));
    if(!process.stdout.write(Buffer.concat([a,b,c])))await once(process.stdout,'drain');
  }
}
dump().catch(e=>{console.error(e);process.exitCode=1;});
"""


def norm(x, center=True):
    x = x.reshape(len(x), -1)
    if center:
        x = x-x.mean(axis=1, keepdims=True)
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def pool(x, n):
    return x.reshape(len(x), 128//n, n, 128//n, n).mean(axis=(2, 4))


def metrics(x):
    # Mean luminance per cell and four unsigned gradient orientation bins.
    z = pool(x, 8)
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), "reflect")
    a, b = p[:, :, 2:]-p[:, :, :-2], p[:, 2:]-p[:, :-2]
    a = a[:, :-2]+2*a[:, 1:-1]+a[:, 2:]
    b = b[:, :, :-2]+2*b[:, :, 1:-1]+b[:, :, 2:]
    mag = np.sqrt(a*a+b*b)
    bins = (np.arctan2(b, a)*(4/np.pi)).round().astype("i1") % 4
    hog = np.stack([pool(mag*(bins == j), 16) for j in range(4)], axis=1)
    f = np.column_stack((norm(z), norm(hog, False)))/np.float32(np.sqrt(2))
    distance = 1-f @ f.T
    # A second, alignment-tolerant estimate of near duplicates. Test the
    # central crop against 9 shifts and a horizontal flip in both directions.
    crop = norm(z[:, 2:14, 2:14])
    corr = np.full_like(distance, -1)
    for y in range(1, 4):
        for i in range(1, 4):
            patch = z[:, y:y+12, i:i+12]
            for v in (patch, patch[:, :, ::-1]):
                corr = np.maximum(corr, crop @ norm(v).T)
    return distance, np.maximum(corr, corr.T)


def summary(d, corr, n):
    keep = np.ones(n, bool)
    picked = 0
    for i in range(n):
        if keep[i]:
            picked += 1
            keep &= d[i, :n] > 0.30
    return [picked, int(np.triu(corr[:n, :n] > 0.90, 1).sum())]


def batches(ids):
    assert len(ids) % 20 == 0
    n = len(ids)//20
    with subprocess.Popen(["node", "-e", JS], cwd=TURBO, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(json.dumps(ids).encode())
            proc.stdin.close()
            for i in range(20):
                data = proc.stdout.read(n*49152)
                assert len(data) == n*49152
                yield np.frombuffer(data, "u1").reshape(n, 3, 128, 128).transpose(1, 0, 2, 3)
            assert proc.stdout.read(1) == b"" and proc.wait() == 0
        finally:
            if proc.poll() is None:
                proc.terminate()


def run():
    import cv2
    cv2.setNumThreads(1)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalcatface_extended.xml")
    assert not detector.empty()
    baseline = json.loads((ROOT/"prism"/"scores.json").read_text())
    queue = json.loads((ROOT/"prism"/"queue.json").read_text())
    paired = json.loads((ROOT/"prism"/"paired.json").read_text())
    edition = [(3*scene+c, queue[3*ix+c][n])
               for ix, scene in enumerate([s for s in range(21) if s != 5])
               for n in range(64) for c in range(3)]
    # Same slot order, 13 fresh random bits per input and two round bits.
    rng = np.random.default_rng(74831)
    free = [(t, (s & 0x78000) | (int(rng.integers(8192)) << 2) | ((i % 192)//48))
            for i, (t, s) in enumerate(edition)]
    model = hashlib.sha256((TURBO/"student"/"student.bin").read_bytes()).hexdigest()
    fixtures = json.loads((TURBO/"fixtures.json").read_text())
    assert model == fixtures["studentModel"]
    results = dict(model=model, delta=fixtures["deltaModel"], inputs=fixtures["inputs"])
    for group, ids, counts in [("queues", edition, [48, 192]),
                               ("random", paired, [100]), ("free", free, [48, 192])]:
        reports = {k: {str(c): [] for c in counts} for k in ["prism", "compact", "delta"]}
        hits = [0] * len(reports)
        for i, pair in enumerate(batches(ids)):
            for j, (name, raw) in enumerate(zip(reports, pair)):
                d, corr = metrics(raw.astype("f4"))
                hits[j] += sum(len(detector.detectMultiScale(x, 1.05, 3, minSize=(24, 24))) > 0
                               for x in raw)
                for n in counts:
                    reports[name][str(n)].append(summary(d, corr, n))
            if (i+1) % 5 == 0:
                print(group, i+1, "of 20", flush=True)
        for j, report in enumerate(reports.values()):
            for count, rows in report.items():
                unique, similar = np.mean(rows, axis=0)
                report[count] = dict(compositions=float(unique), similar_pairs=float(similar),
                                     by_scene=rows)
            report.update(n=len(ids), face_hits=int(hits[j]))
        if group in baseline:
            for n in counts:
                key = str(n) if group == "queues" else "diversity"
                assert reports["prism"][str(n)]["by_scene"] == baseline[group]["prism"][key]["by_scene"]
        print(group, [(k, r["face_hits"], [r[str(n)]["compositions"] for n in counts])
                      for k, r in reports.items()], flush=True)
        results[group] = reports
    dest = TURBO/"tmp"
    dest.mkdir(exist_ok=True)
    (dest/"perception.json").write_text(json.dumps(results, indent=2)+"\n")
    return results


if __name__ == "__main__":
    run()
