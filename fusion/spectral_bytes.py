"""Independent integer JPEG writer for evaluating the exported network.

Pillow/libjpeg decodes the actual bytes. Floating point inverse transforms
are used only during training and when measuring quantization error.
"""
from io import BytesIO
import numpy as np
from PIL import Image
import torch
from spectral import YQ, CQ, layout


def marker(tag, payload):
    return b"\xff"+bytes((tag,))+(len(payload)+2).to_bytes(2, "big")+bytes(payload)


def scan(channel, k, end=None):
    return marker(218, [1,channel+1,0,k,k if end is None else end,0])


def code(x):
    size = abs(x).bit_length()
    prefix = ((1<<(7-size))-1)<<1
    bits = x if x>=0 else x+(1<<size)-1
    return (prefix<<size)|bits


class Jpeg:
    def __init__(self, spec):
        y, c = spec[:2]
        self.size = spec[2] if len(spec)==3 else 128
        self.side = self.size//8
        self.blocks = self.side**2
        eob = bytes([255,0,0,127 if self.size==128 else 31])
        self.count = y+2*c
        def table(seq, n):
            return (seq+[2]*64)[:n]+[1]*(64-n)
        dht = [1]*8+[0]*8+list(reversed(range(8)))
        ac = dht.copy()+[(self.blocks.bit_length()-1)*16]
        ac[8]=1
        self.head = (b"\xff\xd8"+marker(224, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0")
                     +marker(219, [0]+table(YQ,y)+[1]+table(CQ,c))
                     +marker(194, [8,*(self.size.to_bytes(2,"big")*2),3,1,17,0,2,17,1,3,17,1])
                     +marker(196, [0]+dht+[16]+ac))
        self.tail = b"".join(scan(j,k,63)+eob for j,k in enumerate([y,c,c]) if k<64)+b"\xff\xd9"
        self.books = np.asarray([code(i) for i in range(-127,128)], "u1")
        assert len(set(self.books.tolist()))==255 and 255 not in self.books
        self.headers = np.stack([np.frombuffer(scan(j,k),dtype="u1") for j,k,q in layout(spec)])

    def files(self, t):
        assert t.dtype==torch.uint8 and t.shape[1:]==(self.count,self.side,self.side)
        values=t.cpu().numpy().reshape(len(t),self.count,self.blocks).astype("i2")-64
        assert values.min()>=-64 and values.max()<=63
        values[:,:3,1:]=np.diff(values[:,:3],axis=2)
        scans=np.empty((len(t),self.count,10+self.blocks),dtype="u1")
        scans[:,:,:10]=self.headers
        scans[:,:,10:]=self.books[values+127]
        return [self.head+row.tobytes()+self.tail for row in scans]

    def rgb(self,t):
        frames=[]
        for blob in self.files(t):
            with Image.open(BytesIO(blob)) as f:
                assert f.format=="JPEG" and f.size==(self.size,self.size) and f.mode=="RGB"
                frames.append(np.asarray(f))
        return torch.from_numpy(np.stack(frames)).permute(0,3,1,2).to(t.device)
