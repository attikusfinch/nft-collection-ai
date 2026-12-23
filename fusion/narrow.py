"""Optional byte-wide word deltas, with an exact full-width base table.

Rounding is applied only when building a new candidate. The exported
model still contains ordinary integer word grids. The TVM compiler can
prove that two independent 16-bit rows may share a register during the
word sum. No approximate unpack operation is used by TVM.
"""
import torch


def quantized_delta(values, step):
    # The same constant may be moved between all the words of one group
    # and all the words of a different group. Pick the origin with the
    # smallest squared error for each position, including the anchor's
    # correction for the mean error. At the optimum, residuals lie
    # in an interval of length step. Enumerate all circular cuts of
    # their residues, including the case of equal residues.
    relative = values-values.amin(0)
    best,loss = None,None
    for origin in relative:
        q = ((relative-origin)/step).floor()
        q -= q.amin(0)
        err = relative-q*step
        score = (err-err.mean(0)).square().sum(0)
        if best is None:
            best,loss = q,score
        else:
            best = torch.where(score<loss,q,best)
            loss = torch.minimum(score,loss)
    return best


@torch.no_grad()
def compact(layer, shift):
    assert layer.has_words and layer.extra and (shift==-1 or 1<=shift<=8)
    w,b,s = layer.discrete()
    widths = layer.sizes
    groups = list(b.split(widths,dim=0))
    live = [i for i,v in enumerate(groups) if (v!=v[0]).any()]
    if len(live)<2:
        return None
    # Keep the smallest active grid at full precision.
    anchor = min(live,key=lambda i:widths[i])
    narrow = [i for i in live if i!=anchor]
    if shift==-1:
        # A different integer step per output filter, with no runtime
        # search. Leave room for rounding every active group up. Per-site
        # clipping is only a fallback near the full 16-bit range.
        ranges = sum(groups[i].amax(0)-groups[i].amin(0) for i in narrow)
        step = (ranges.amax(1,keepdim=True)/(255-len(narrow))).ceil().clamp(1,256)
        scheme = dict(units=step.flatten().int().tolist())
        report = dict(minUnit=int(step.min()), maxUnit=int(step.max()), meanUnit=float(step.mean()))
    else:
        step = 1 << shift
        scheme = report = dict(shift=shift)
    codes = [quantized_delta(groups[i],step) for i in narrow]
    span = sum(q.amax(0) for q in codes)
    pos = w.clamp_min(0).sum(2)*63
    neg = w.clamp_max(0).sum(2)*63
    if layer.route>=0:
        pos = pos.amax(1,keepdim=True)
        neg = neg.amin(1,keepdim=True)
    base = groups[anchor]
    full_span = base.amax(0)-base.amin(0)
    budget = ((65535-pos+neg-full_span)/step).floor().clamp(0,255)
    overflow = span>budget
    if overflow.any():
        # For exceptional positions distribute the limited number of
        # codes in proportion to the range consumed by each word group.
        scales = torch.minimum(torch.ones_like(span),budget/span.clamp_min(1))
        codes = [torch.minimum(q,(q.amax(0)*scales).floor()) for q in codes]
    out = [torch.zeros_like(a) for a in groups]
    for i,q in zip(narrow,codes):
        out[i] = q*step
    rest = sum(t.amax(0) for t in out)
    assert (rest<=255*step).all()
    correction = sum((g-h).mean(0) for i,(g,h) in enumerate(zip(groups,out)) if i!=anchor)
    lower = -32768-neg-base.amin(0)
    upper = 32767-pos-rest-base.amax(0)
    assert (lower<=upper).all()
    correction = correction.round().clamp(min=lower,max=upper)
    out[anchor] = base+correction
    target = torch.cat(out)
    exact = layer.w*s[:,None,None]
    offset = ((exact-w)*layer.center).sum(2)+s[:,None]*.5
    # Set the centre of the quantization bin. Merely adding an integer
    # delta to a half-integer can flip tie-to-even rounding by one.
    layer.b.copy_((target-layer.bias_shift(offset))/s[None,:,None])
    assert torch.equal(layer.discrete()[1],target)
    layer.narrow = dict(anchor=anchor,**scheme)
    return dict(layer=layer.name,anchor=anchor,**report,positions=span.numel(),limited=int(overflow.sum()),
                maximum=int((rest/step).max()))


def compact_all(net, indexes):
    adjustable = [layer for layer in net.layers if layer.has_words]
    assert len(indexes)==len(adjustable)
    reports=[]
    for layer,shift in zip(adjustable,indexes):
        if shift:
            q=compact(layer,shift)
            if q is not None:
                reports.append(q)
    return reports
