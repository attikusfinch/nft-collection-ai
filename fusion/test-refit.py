"""Compare the compact conditional regression to a dense reference."""

import torch
import torch.nn.functional as F
from refit import Design, compress


def exercise(branches, words):
    n, p, d, m = 91, 6, 5, 8
    width=d*branches
    x=torch.randn(n,p,d,dtype=torch.float64)
    f=x*.8+torch.randn_like(x)*.2
    route=torch.arange(n)%branches
    y=torch.cat((F.one_hot(torch.arange(n)%3,3),F.one_hot(torch.arange(n)%5,5)),1).double()
    which=torch.arange(y.size(1)) if words else None
    active=Design(d,p,branches,which,"cpu")
    for sl in (slice(0,1),slice(1,26),slice(26,None)):
        active.add(x[sl],f[sl],y[sl],route[sl])
    reg,damp=.008,.024
    fit=active.result(reg,damp)
    # The explicit dense system includes one intercept per
    # (attribute, site), or one shared intercept for a plain convolution.
    def bank(v):
        return (F.one_hot(route,branches)[:,None,:,None]*v[:,:,None,:]).reshape(-1,width)
    q,t=bank(x),bank(f)
    a=torch.kron(y,torch.eye(p,dtype=x.dtype)) if words else x.new_ones((n*p,1))
    ridge=(a.T@a).diagonal().mean()*reg
    gram=a.T@a+torch.eye(a.size(1),dtype=a.dtype)*ridge
    project=a@torch.linalg.solve(gram,a.T)
    h=q.T@(q-project@q)
    scale=h.diagonal().mean()
    amount=damp*scale
    torch.testing.assert_close(h/scale+torch.eye(width)*damp,fit.h,atol=1e-8,rtol=1e-8)
    w=torch.randn(m,width,dtype=x.dtype)
    w[0].zero_()
    w[1,:d-2]=0
    for retained in (d,2):
        approx=compress(w,fit,d,retained)
        grids=fit.correction(approx,w)
        bias=grids.transpose(1,2).reshape(-1,m)
        assert not approx[w==0].any()
        assert approx.reshape(m,branches,d).count_nonzero(2).max()<=retained
        for j in range(m):
            keep=approx[j]!=0
            design=torch.cat((q[:,keep],a),dim=1)
            size=int(keep.sum())
            penalty=torch.full((design.size(1),),float(ridge),dtype=x.dtype)
            penalty[:size]=amount
            rhs=design.T@(t@w[j])
            rhs[:size]+=amount*w[j,keep]
            solution=torch.linalg.solve(design.T@design+torch.diag(penalty),rhs)
            torch.testing.assert_close(solution,torch.cat((approx[j,keep],bias[:,j])),atol=1e-8,rtol=1e-8)
    print("Matches full ridge solve with and without pruning",branches,"banks, spatial grids",words)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.manual_seed(1377)
    for words in (False,True):
        for banks in (1,3,5):
            exercise(banks,words)
