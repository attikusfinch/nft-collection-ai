"""Verify the JPEG bitstream and quantify the effect of truncation alone."""
import argparse
import io
import json
import subprocess
import numpy as np
import torch
from scipy.fft import dctn
from PIL import Image

from spectral import basis, layout, ZIG, rgb_of
from spectral_bytes import Jpeg
from vocabulary import CACHE,HERE


def project(frames,spec):
    r,g,b=frames.astype("f").transpose(3,0,1,2)
    y=.299*r+.587*g+.114*b
    parts=[y-128,(b-y)/1.772,(r-y)/1.402]
    assert frames.shape[1]==frames.shape[2]==(spec[2] if len(spec)==3 else 128)
    grid=frames.shape[1]//8
    u=np.stack(parts,1).reshape(len(frames),3,grid,8,grid,8)
    x=dctn(u.transpose(0,1,2,4,3,5),axes=(-2,-1),norm="ortho")
    x=x.reshape(len(frames),3,grid,grid,64)
    return np.stack([x[:,c,:,:,ZIG[k]]/q for c,k,q in layout(spec)],3).round().clip(-64,63)


def files(coeff,spec):
    prog="""
const {jpeg,jpegLayout}=require('./spectral.cjs');
const spec=JSON.parse(process.argv[1]),{K,blocks}=jpegLayout(spec),n=blocks*K;
const bytes=require('fs').readFileSync(0);
const outputs=[];
for(let k=0;k<bytes.length;k+=n)outputs.push(jpeg(bytes.subarray(k,k+n),spec));
process.stdout.write(Buffer.concat(outputs));
"""
    data=subprocess.check_output(["node","-e",prog,json.dumps(spec)],
                                 cwd=HERE,input=(coeff+64).astype("u1").tobytes())
    assert len(data)%len(coeff)==0
    n=len(data)//len(coeff)
    return [data[i:i+n] for i in range(0,len(data),n)]


def verify(spec,x):
    coeff=project(x,spec)
    matrix,_=basis(spec)
    ref=rgb_of(torch.tensor(coeff).permute(0,3,1,2),matrix)
    ref=(ref.permute(0,2,3,1)*127.5+127.5).round().numpy()
    blobs=files(coeff,spec)
    original=torch.from_numpy((coeff+64).astype("u1")).permute(0,3,1,2)
    assert blobs==Jpeg(spec).files(original)
    decoded=np.stack([np.asarray(Image.open(io.BytesIO(v)).convert("RGB")) for v in blobs])
    assert x.shape==decoded.shape
    decoder=np.abs(ref-decoded)
    err=np.abs(x.astype("f")-decoded)
    print(spec,len(blobs[0]),"MAE to reference",float(decoder.mean()),"peak",float(decoder.max()),
          "to teacher",float(err.mean()),"p99",float(np.quantile(err,.99)),flush=True)
    assert decoder.mean()<1.0 and decoder.max()<=5
    return decoded


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--teacher", action="store_true",help="Use the local validation set and write a sheet")
    parser.add_argument("--native", action="store_true",help="Test native 256px scans")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.native:
        source=CACHE/"native256/style-0-neck-0/round-036.npz"
        specs=[(24,5,256),(28,6,256),(30,7,256),(32,6,256),(36,6,256)]
        side=256
    else:
        source=CACHE/"kitten-256/round-036.npz"
        specs=[(15,3),(21,6),(28,6),(28,10),(36,10),(45,15)]
        side=128
    if args.teacher:
        with np.load(source) as f:
            x=f["x"][:64]
    else:
        rng=np.random.default_rng(509)
        x=rng.integers(0,256,(9,side,side,3),dtype=np.uint8)
        x[0]=0
        x[1]=255
        x[2,:,:side//2]=[0,255,0]
        x[2,:,side//2:]=[255,0,255]
        x[3]=np.arange(side,dtype=np.uint8)[None,:,None]
    results=[x[:7]]
    for spec in specs:
        results.append(verify(spec,x)[:7])
    if args.teacher:
        sheet=np.stack(results).transpose(0,2,1,3,4).reshape(len(results)*side,-1,3)
        Image.fromarray(sheet).save(CACHE/f"codec-{side}.png")
