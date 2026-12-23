"""Covariance-aware joint rounding for the shared 128px color projection.

One detail coefficient affects three outputs, one color coefficient affects
four. Evaluate changes in the *expanded* RGB responses while charging the
runtime cost to the smaller factored matrix. Exact additive sharing is
preserved, including the same integer scale across every 2x2 color cell.
"""
import numpy as np
import torch


def layout():
    pixel = np.arange(48)%16
    group = (pixel//8)*2 + (pixel%4)//2
    color = 16 + 4*(np.arange(48)//16)+group
    return pixel,color,group


def solve(target,gram,cost,rounds=10):
    assert target.shape[0]==28 and cost>=0
    pixel,color,_ = layout()
    n,d = target.shape
    q = np.rint(target).astype(np.int32)
    if np.abs(q).max()>127:
        # Large but cancelling terms can still have a legal expansion.
        # Keep their certified representation in that unusual case.
        return q
    raw = q[pixel]+q[color]
    grad = ((raw-target[pixel]-target[color])@gram)
    hist = np.zeros((n,128),np.int32)
    idx = np.arange(n)
    for c in range(d):
        hist[idx,np.abs(q[:,c])] += 1
    step = np.arange(-3,4,dtype=np.int32)[None]
    weight = gram.diagonal().mean()*cost
    # Every output has exactly one detail and one color row. Within
    # each half no two rows affect the same output. Update in parallel.
    halves = [(np.arange(16),np.where(pixel[None,:]==np.arange(16)[:,None])[1].reshape(16,3)),
              (np.arange(16,28),np.where(color[None,:]==np.arange(16,28)[:,None])[1].reshape(12,4))]
    for t in range(rounds):
        updates = 0
        for c in (range(d) if not t%2 else reversed(range(d))):
            for ids,affects in halves:
                old = q[ids,c]
                trial = (old[:,None]+step).clip(-127,127)
                diff = trial-old[:,None]
                g = grad[affects,c].sum(1,keepdims=True)
                loss = 2*g*diff + affects.shape[1]*gram[c,c]*diff**2
                if weight:
                    k,before = np.abs(trial),np.abs(old[:,None])
                    add = (k>1)&(hist[ids[:,None],k]==0)
                    remove = (before>1)&(hist[ids[:,None],before]==1)
                    terms = (k!=0).astype(float)-(before!=0)
                    groups = (k!=before)*(add.astype(float)-remove)
                    loss += weight*(terms+groups*26/44)
                allowed = np.abs(raw[affects,c][:,:,None]+diff[:,None,:]).max(1)<=127
                loss[~allowed]=np.inf
                best = loss.argmin(1)
                keys = (np.arange(len(ids)),best)
                change = np.where(loss[keys]<-1e-9,diff[keys],0)
                updates += np.count_nonzero(change)
                hist[ids,np.abs(old)] -= 1
                q[ids,c] += change
                hist[ids,np.abs(q[ids,c])] += 1
                raw[affects,c] += change[:,None]
                grad[affects] += change[:,None,None]*gram[None,None,c]
        if not updates:
            break
    assert (hist>=0).all() and (hist.sum(1)==d).all()
    assert np.array_equal(raw,q[pixel]+q[color])
    return q


@torch.no_grad()
def refine_projection(layer,gram,cost):
    from coupled import expand,groups
    assert hasattr(layer,"projection")
    basis,original,bias=layer.projection
    block = groups(layer.w.device)
    use = torch.cat([block,torch.arange(4,device=layer.w.device).repeat(3)])
    scale = torch.exp2(layer.k)
    k = torch.stack([scale[block.repeat(3)==i].min() for i in range(4)])
    assert torch.equal(k[block.repeat(3)],scale)
    factor=k[use][:,None]
    target = (basis[:,0]*factor).double().cpu().numpy()
    q = solve(target,gram,cost)
    candidate = expand((torch.from_numpy(q).to(basis)/factor)[:,None,:])
    def score(w):
        residual = ((w[:,0]-original[:,0])*scale[:,None]).double().cpu().numpy()
        return float(((residual@gram)*residual).sum()/len(residual))
    before,after = score(layer.w),score(candidate)
    if cost==0:
        assert after<=before+1e-5
    prev = (layer.w.clone(),layer.b.clone(),layer.k.clone())
    layer.w.copy_(candidate)
    layer.b.copy_(bias+((original-candidate)*layer.center).sum(2)[None])
    layer.certify()
    if not torch.equal(layer.k,prev[-1]):
        # The scale may never change independently within a shared cell.
        # A rejected refinement keeps the original certified projection.
        for tensor,value in zip((layer.w,layer.b,layer.k),prev):
            tensor.copy_(value)
        after=before
    return [round(before,6),round(after,6)]
