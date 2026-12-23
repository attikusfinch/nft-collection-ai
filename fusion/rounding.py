"""Post-training integer coordinate descent on individual filters.

The covariance objective is measured on the activations of the float model
under training prompts only. In addition to the squared response error, an
optional cost accounts for nonzero terms and distinct multipliers in TVM.
No weights, stochastic branches or correction code are added at runtime.
"""
import numpy as np
import torch
from prune import covariance


def solve(target, gram, cost=0.0, rounds=10, width=None):
    # One coordinate for all output rows at a time. Coordinate descent
    # improves the predicted response error for correlated feature maps.
    n, d = target.shape
    q = np.rint(target).astype(np.int32)
    idx = np.arange(n)
    width = width or d
    assert d % width == 0 and np.abs(q).max()<=127
    # A multiplier can only be shared inside the same chosen matrix.
    hist = np.zeros((d//width,n,128), np.int32)
    for c in range(d):
        hist[c//width,idx, np.abs(q[:, c])] += 1
    step = np.array([-2,-1,0,1,2], np.int32)[None]
    weight = gram.diagonal().mean()*cost
    grad = (q-target) @ gram
    for t in range(rounds):
        updates = 0
        for c in (range(d) if not t%2 else reversed(range(d))):
            old = q[:, c].copy()
            trial = (old[:, None]+step).clip(-127,127)
            delta = trial-old[:, None]
            loss = 2*grad[:, c, None]*delta+gram[c,c]*delta**2
            if weight:
                k = np.abs(trial)
                before = np.abs(old[:, None])
                introduce = (k>1) & (hist[c//width,idx[:, None],k] == 0)
                remove = (before>1) & (hist[c//width,idx[:, None],before] == 1)
                terms = (k!=0).astype(float)-(before!=0)
                groups = (k!=before)*(introduce.astype(float)-remove)
                loss += weight*(terms + groups*26/44)
            best = np.argmin(loss, axis=1)
            change = np.where((target[:,c]!=0)&(loss[idx,best]<-1e-10),delta[idx,best],0)
            updates += np.count_nonzero(change)
            hist[c//width,idx, np.abs(old)] -= 1
            q[:, c] += change
            hist[c//width,idx, np.abs(q[:,c])] += 1
            grad += change[:,None]*gram[None,c]
        if not updates:
            break
    assert not np.any(q[target==0])
    assert (hist>=0).all() and (hist.sum(2)==width).all()
    return q


@torch.no_grad()
def refine(teacher, student, cost, batches=16, projection=None, head_only=False):
    assert cost>=0
    grams = covariance(teacher, batches)
    improvements = []
    for layer, h in zip(student.layers[1:], grams):
        if head_only and layer is not student.layers[-1]:
            continue
        if teacher.shape.coupled and layer is student.layers[-1]:
            if projection is not None:
                from projection import refine_projection
                improvements.append(refine_projection(layer,h.numpy(),projection))
            continue
        scale = torch.exp2(layer.k).view(-1,1)
        old = layer.w
        target = (old*scale[:,:,None]).reshape(-1,old.size(-1)).double().cpu().numpy()
        gram = h.numpy()
        q = solve(target, gram, cost, width=layer.w.size(-1))
        def variance(val):
            a = val-target
            return float(((a@gram)*a).sum()/len(a))
        before, after = variance(np.rint(target)), variance(q)
        if not cost:
            assert after<=before+1e-7
        # Preserve the old preactivation at the calibration mean. Recheck
        # every row over the full 6-bit input cube with the new weights.
        rounded = torch.from_numpy(q).to(old).reshape_as(old)/scale[:,:,None]
        move = (old-rounded)@layer.center
        layer.b.add_(layer.bias_shift(move))
        old.copy_(rounded)
        layer.certify()
        improvements.append([round(before,6),round(after,6)])
    return improvements
