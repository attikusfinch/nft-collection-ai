"""Native detail supervision in the spatial frequency domain.

Block energy is compared on aligned and half-shifted windows. A line at
a JPEG boundary contributes to the shifted transform even if each stored
block is completely flat. Matching the distribution of the fine bands
relative to nearby coarse detail discourages sharpening smooth regions.
This loss is discarded when the integer generator is exported.
"""
import torch
from torch import nn
import torch.nn.functional as F
from contours import grouped_distance
from spectral import layout, project_filters


class BandLoss(nn.Module):
    def __init__(self, spectrum):
        super().__init__()
        # Restore the orthonormal basis. Use the same luminance transform
        # as the JPEG encoder without depending on its quantizer scales.
        n = spectrum[0]
        assert n>=15
        filt=project_filters(spectrum)
        rows=[filt[i]*quant for i,(channel,k,quant) in enumerate(layout(spectrum)) if channel==0 and k>0]
        self.register_buffer("filters",torch.stack(rows))
        ends=[k for k in (3,6,10,15,21,28,36,45,55) if k<n]
        if n-(ends[-1] if ends else 1)<3:
            ends=ends[:-1]
        steps=[1,*ends,n]
        groups=torch.zeros(len(steps)-1,n-1,1,1)
        for i,(a,b) in enumerate(zip(steps,steps[1:])):
            groups[i,a-1:b-1]=1./(b-a)
        self.register_buffer("groups",groups)

    def features(self,x):
        # All 8x8 windows at half-block strides, including both seams.
        coeff=F.conv2d(x,self.filters,stride=4)
        bands=F.conv2d(coeff.square(),self.groups)
        energy=.5*torch.log(bands+.0004)
        context=F.avg_pool2d(energy[:,:2].mean(1,keepdim=True),3,1,1,count_include_pad=False)
        relative=energy[:,2:]-.8*context
        return torch.cat((energy,relative),dim=1)

    def forward(self,fake,real):
        with torch.autocast(device_type=real.device.type,enabled=False):
            x=torch.cat((fake,real)).float()
            f=self.features(x)
            # Compare marginal distributions and variation by position
            # within a JPEG block. No example-specific edge targets.
            def variation(t):
                a=F.avg_pool2d(t[:,:,:-1,:-1],2)
                delta=t[:,:,::2,::2][:,:,:-1,:-1]-a
                return delta.mean((0,2,3))
            a,b=f.chunk(2)
            return grouped_distance(f)+.55*F.l1_loss(variation(a),variation(b))
