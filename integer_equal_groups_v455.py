"""Integer equal-group receipts from a positive total and explicitly bounded counts."""
from math import isqrt

def solve(total,g_min,g_max,known_per_group,unknown_min):
    if any(type(z) is not int for z in (total,g_min,known_per_group,unknown_min)):
        raise ValueError('integer units required')
    if g_max is not None and type(g_max) is not int:
        raise ValueError('integer groups bound required')
    if total<=0 or g_min<1 or known_per_group<0 or unknown_min<0:
        raise ValueError('unsupported domain')
    if total>10**8:
        raise ValueError('bound explicit enumeration')
    pairs=set()
    for k in range(1,isqrt(total)+1):
        if total%k:continue
        for g in (k,total//k):
            if g<g_min or g_max is not None and g>g_max:continue
            rem=total//g-known_per_group
            if rem>=unknown_min:pairs.add((g,rem))
    feasible=sorted(pairs)
    status='inconsistent' if not feasible else 'certified' if len(feasible)==1 else 'underdetermined'
    return dict(status=status,feasible=feasible)
