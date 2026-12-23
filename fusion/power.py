"""Match the frequency spectrum of generated pictures to real examples.

Comparing average power across a batch imposes no pixel-wise alignment.
A separate statistic for the harmonics of the upsampling grid prevents
single-frequency checkerboards from hiding in a wide frequency band.
A Hann window keeps the image boundary out of the high-frequency bins.
"""
import torch
from torch import nn
import torch.nn.functional as F


class SpectrumLoss(nn.Module):
    def __init__(self, size=128):
        super().__init__()
        window = torch.hann_window(size)
        self.register_buffer("window",window[:,None]*window[None,:])
        d = torch.arange(size).float()
        a,b = torch.meshgrid(torch.minimum(d,size-d),d[:size//2+1],indexing="ij")
        radius = (a*a+b*b).sqrt()
        # Normalize for the strong 1/f decay of typical natural images.
        self.register_buffer("gain",radius.square().clamp_min(1))
        self.register_buffer("harmonics",(a.remainder(8)==0)&(b.remainder(8)==0)&(radius>=8))

    def forward(self, generated, teacher):
        # Float32 fft produces a complex output. Do not run bf16 fft inside AMP.
        with torch.autocast(device_type=generated.device.type,enabled=False):
            x = torch.cat((generated,teacher)).float()
            y = 0.299*x[:,0:1]+0.587*x[:,1:2]+0.114*x[:,2:3]
            v = torch.cat((y,x[:,0:1]-y,x[:,2:3]-y),dim=1)
            f = torch.fft.rfft2(v*self.window,norm="ortho")
            watts = (f.real.square()+f.imag.square())*self.gain
            def power(t):
                return t.mean(0).add(0.02).log()
            a,b = (power(t) for t in watts.chunk(2))
            # The smoothed score matches broad bands. At known harmonics
            # measure excess only, since extra frequency spikes are harmful.
            matches = F.avg_pool2d(a-b,4,4,ceil_mode=True).abs().mean()
            spikes = (F.relu(a-b-0.25)*self.harmonics).sum()
            return matches + 0.28*spikes/(3*self.harmonics.sum())
