"""Allocate a fixed error allowance over independent integer row choices."""
import torch


def row_cost(terms,low,high,k,levels):
    threshold = (levels+1) * 2**k
    # Favor a simple bit mask where both activation bounds are proven.
    cut = torch.where(high<threshold,torch.where(low>=0,70,189),
                      torch.where((high<2*threshold)|(low>=threshold-32768),339,382))
    order = terms.abs().sort(1).values
    distinct = ((order>1)&(order!=torch.nn.functional.pad(order[:,:-1],(1,0)))).sum(1)
    return (terms!=0).sum(1)*44 + distinct*26 + cut


def choose(loss,cost,allowance):
    """Minimize estimated row cost subject to an aggregate error allowance.

    Solve the Lagrangian and then spend any residual budget on beneficial
    discrete substitutions. There is no claim of global integer optimality.
    """
    assert allowance>=0 and torch.isfinite(loss).any(dim=0).all()
    columns = torch.arange(loss.size(1))
    low = loss.amin(0)
    budget = float(low.sum())+float(allowance)
    def solve_price(price):
        return (loss+price*cost).argmin(0)
    def fits(keys):
        return float(loss[keys,columns].sum())<=budget+1.e-10
    small,big = 0.,1.
    best = solve_price(0.)
    while fits(solve_price(big)) and big<1.e8:
        big *= 2
    for _ in range(48):
        mid = (small+big)/2
        pick = solve_price(mid)
        if fits(pick):
            small,best = mid,pick
        else:
            big = mid
    while True:
        current = loss[best,columns]
        extra = loss-current
        saved = cost[best,columns]-cost
        ok = (saved>0)&(extra<=budget-current.sum())
        if not ok.any():
            break
        score = torch.where(ok,saved/extra.clamp_min(1.e-12),0.)
        key = int(score.flatten().argmax())
        row,j = divmod(key,len(columns))
        best[j] = row
    # When two choices have identical cost, use the better prediction.
    best = torch.where(cost==cost[best,columns],loss,torch.inf).argmin(0)
    assert fits(best)
    return best
