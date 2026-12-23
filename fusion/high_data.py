"""Render original 256px teacher frames without the 128px reduction.

Both resolutions use the same text, seed, prompt order and batch boundaries.
Each published round is complete. Re-running the script checks the manifest
and resumes at the first missing round. No held-out pair is enumerated here.
"""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import time
import numpy as np

from vocabulary import CACHE, combinations, holdout


def order(style, neck, r):
    seq = style*4+neck
    data = combinations()
    assert len(data)==224 and not any(holdout(a,b) for _,a,b in data)
    rng = np.random.default_rng((13415+250*seq if seq else 9000)+r)
    ids = rng.permutation(len(data))
    labels = np.asarray(data,dtype=np.int32)[ids]
    views = (r+ids*3+seq)%4
    seeds = (73000000+100000*seq if seq else 68000000)+r*1024+ids
    return ids+len(data)*views,labels,seeds,views


def low_path(s,n):
    return CACHE/f"extras/style-{s}-neck-{n}" if s or n else CACHE/"kitten-256"


def check_order(style,neck,r):
    src = low_path(style,neck)/f"round-{r:03}.npz"
    ix,y,seeds,views = order(style,neck,r)
    with np.load(src,allow_pickle=False) as a:
        for key,x in (("labels",y),("seeds",seeds),("views",views)):
            np.testing.assert_array_equal(a[key],x)
    assert len(set(ix))==len(ix)
    assert len(ix)==224 and min(ix)>=0 and max(ix)<896


def teacher_features(folder, prompts, cached):
    from teacher_data import encode
    if (cached/"emb/texts.json").exists():
        return encode(prompts,cached)
    with tempfile.TemporaryDirectory(dir=folder,prefix="qwen-") as tmp:
        assert Path(tmp).resolve().parent == folder.resolve()
        embedding = encode(prompts,Path(tmp))
        gc.collect()
    return embedding


def launch(args):
    start = time.monotonic()
    seen = combinations()
    total = checks = 0
    for s in args.styles:
        for n in args.neck:
            folder = CACHE/f"native256/style-{s}-neck-{n}"
            rounds = [*range(8),8 if s or n else 36]
            if args.shared_validation and not (s or n):
                rounds.extend([37,38,39])
            if args.check_schedule:
                for r in rounds:
                    check_order(s,n,r)
                checks += 224*len(rounds)
                continue
            if args.only_train:
                rounds=rounds[:8]
            pending = [r for r in rounds if not (folder/f"round-{r:03}.npz").exists()]
            from extra_data import describe
            prompts = [describe(pair,s,n,v) for v in range(4) for pair in seen]
            folder.mkdir(parents=True,exist_ok=True)
            manifest = folder/"texts.json"
            if manifest.exists():
                assert json.loads(manifest.read_text()) == prompts
            else:
                manifest.write_text(json.dumps(prompts,indent=2))
            if not pending:
                continue
            from teacher_data import teacher,torch,sheet,render
            print("encoding",folder.name,flush=True)
            cached = low_path(s,n)
            if (cached/"texts.json").exists():
                assert json.loads((cached/"texts.json").read_text())==prompts
            emb = teacher_features(folder,prompts,cached)
            pipe = teacher.decoder()
            pipe.set_progress_bar_config(disable=True)
            for r in pending:
                ix,labels,seeds,views = order(s,n,r)
                chunks = []
                for j in range(0,len(ix),8):
                    sl = slice(j,j+8)
                    chunks.append(render(pipe,emb,ix[sl].tolist(),seeds[sl],256,output_size=256))
                a = np.concatenate(chunks)
                assert a.shape==(224,256,256,3) and a.dtype==np.uint8
                part = folder/f"round-{r:03}.part.npz"
                np.savez(part,x=a,labels=labels,seeds=seeds,views=views)
                part.replace(folder/f"round-{r:03}.npz")
                total += len(a)
                t = time.monotonic()-start
                print(folder.name,"round",r,"native frames",total,"seconds",round(t),
                      "s/frame",round(t/total,4),flush=True)
                if r==0:
                    sheet(a[:16],4,folder/"preview.png")
                    ref = cached/f"round-{r:03}.npz"
                    if ref.exists():
                        import torch.nn.functional as F
                        check_order(s,n,r)
                        t = torch.from_numpy(a).permute(0,3,1,2).float()
                        small = F.interpolate(t,size=128,mode="bicubic",antialias=True)
                        with np.load(ref,allow_pickle=False) as lo:
                            expected = torch.from_numpy(lo["x"]).permute(0,3,1,2)
                            print("reference MAE",float((small.round().clamp(0,255)-expected).abs().mean()),flush=True)
            del pipe,emb
            gc.collect()
            torch.cuda.empty_cache()
    print("done",total,"rendered",checks,"schedule checks",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--styles",nargs="+",type=int,choices=range(3),default=list(range(3)))
    p.add_argument("--neck",nargs="+",type=int,choices=range(4),default=list(range(4)))
    p.add_argument("--only-train",action="store_true")
    p.add_argument("--shared-validation",action="store_true",help="Render the full four-round common validation set")
    p.add_argument("--check-schedule",action="store_true")
    launch(p.parse_args())
