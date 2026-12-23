"""Small exact regressions for image evaluation. No trained weights needed."""
import argparse
import torch
from torch.nn import functional as F
from neighbors import nearest_squared
from fidelity import mmd, blur_and_edges
from audit import distances
from sharpness import edge_width
from evaluate import make_inputs
from vocabulary import holdout


def test(device):
    torch.set_num_threads(3)
    torch.manual_seed(11)
    for side in (64,128,256):
        def pixels(count):
            return torch.randint(256, (count,3,side,side), dtype=torch.uint8)
        r, q = pixels(19), pixels(13)
        q[0] = r[-1]
        q[-1] = r[0].flip(2)
        # Ensure we also cover multiple tiles and partial final batches.
        ref = torch.cat((r,r.flip(3))).long()
        expected = torch.stack([(x-ref).square().flatten(1).sum(1).min() for x in q])
        got = nearest_squared(r,q.to(device),device,refs=16,queries=8).cpu()
        assert torch.equal(expected,got) and got[0]==got[-1]==0
        r.zero_()
        q.fill_(255)
        extreme = nearest_squared(r,q.to(device),device,refs=16,queries=8)
        assert torch.all(extreme==3*side*side*255**2)
        assert float(distances(q,q)[:, :3].abs().max()) == 0
        x = pixels(15).to(device)
        snap = blur_and_edges(x,side=max(side,128))
        if side==256:
            cross = nearest_squared(r[:16],q[:8].to(device),device)
            assert torch.all(cross==3*side*side*255**2)
        assert 0 < snap["blur"]["mean"] < 1 and snap["faceGradient"]["mean"]>0
    # One isolated monotone edge in every row. An ideal step has
    # unit width. A contrast change alone must not affect the width.
    x=torch.arange(64,device=device,dtype=torch.float32)-31
    for width in (1,2,3,4,5):
        for contrast in (64.,128.,192.):
            edge=x.clamp(0,width)*contrast/width+10
            plane=edge[None,None].expand(2,48,-1).contiguous()
            for image in (plane,plane.flip(2),plane.transpose(1,2)):
                s,n=edge_width(image)
                assert (n==48).all(),(n,width,contrast)
                torch.testing.assert_close(s/n,torch.full_like(s,float(width)))
    flat=torch.zeros(2,64,64,device=device)
    assert not edge_width(flat)[1].any()
    # High-frequency striping has zero net contrast over an even period.
    bars=flat+(torch.arange(64,device=device)%2)*255
    assert not edge_width(bars)[1].any()
    a = torch.randn(721, 24, device=device)
    b = torch.randn_like(a)
    x, y = [F.normalize(t.double(), dim=1) for t in (a,b)]
    gram = (1+x@x.T)**3 + (1+y@y.T)**3 - 2*(1+x@y.T)**3
    exact = float((gram.sum()-gram.trace())/(len(a)*(len(a)-1)))
    assert abs(mmd(a,b)-exact) < 1e-12 and mmd(a,a)==0
    for held in (False,True):
        labels, seeds = make_inputs(True,held,4,"cpu",extra=True)
        assert len(labels)==len(set(seeds))==(7680 if held else 53760)
        assert all(holdout(gear,world)==held for _,gear,world,*_ in labels.tolist())
    print("Exact RGB search, reflections, edge widths, paired MMD, prompt split OK on",device)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    test(p.parse_args().device)
