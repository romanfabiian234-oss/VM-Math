"""Exact best connected DAG for independently scored soft-rollout action heads."""
from math import isfinite
from typing import NamedTuple

class Candidate(NamedTuple):
    log_score: float
    path: tuple
    retained_groups: int


def connected_best(actions, log_stop, depths):
    """Exact under this factorized objective, not exact search of model reasoning.

    Each action is (score, (op, left, right)); refs are typed raw/step pairs.
    Compress each step by the exact bitmask of referenced prior slots. After
    selecting suffix actions, a backwards state is precisely the set of earlier
    slots that must be produced. A node not required by this suffix cannot be
    rescued later: its outgoing edge points forward, not to an earlier node.
    """
    if not 1<=len(actions)<=4 or len(log_stop)!=len(actions):
        raise ValueError('bad depth contract')
    depth_values=tuple(depths)
    if not depth_values or len(depth_values)!=len(set(depth_values)) or any(type(d) is not int or not 2<=d<=len(actions) for d in depth_values):
        raise ValueError('bad selectable depth')
    groups=[];used=0
    for t,options in enumerate(actions):
        group={}
        if len(log_stop[t])!=2 or not all(isfinite(x) for x in log_stop[t]):
            raise ValueError('nonfinite STOP')
        for score,a in options:
            if not isfinite(score) or not isinstance(a,tuple) or len(a)!=3 or a[0] not in ('add','sub','mul'):
                raise ValueError('invalid action')
            prior=0
            for kind,index in a[1:]:
                if type(index) is not int or index<0 or kind not in ('raw','step') or (kind=='step' and index>=t):
                    raise ValueError('future or malformed pointer')
                if kind=='step':prior|=1<<index
            local=(-score,a)
            if prior not in group or local<group[prior]:group[prior]=local
        groups.append(group);used+=len(group)
    best=None
    for depth in depth_values:
        cost=-sum(log_stop[t][int(t+1==depth)] for t in range(depth))
        frontier={1<<(depth-1):(cost,())}
        for t in range(depth-1,-1,-1):
            new={}
            for required,(c,suffix) in frontier.items():
                if not required & (1<<t):continue
                previous=required ^ (1<<t)
                for mask,(s,act) in groups[t].items():
                    key=previous|mask
                    candidate=(c+s,(act,)+suffix)
                    if key not in new or candidate<new[key]:new[key]=candidate
            frontier=new
        z=frontier.get(0)
        if z is not None and (best is None or z<best):best=z
    return None if best is None else Candidate(-best[0],best[1],used)
