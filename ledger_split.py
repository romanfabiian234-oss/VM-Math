"""Exact meet-in-the-middle fallback for sparse two-clue ledgers."""
from ledger_bounds import LedgerResult


def _worlds(rows):
    # Gray codes toggle exactly one event; use constant work per world.
    a=b=c=0
    old=0
    yield a,b,c
    for j in range(1,1<<len(rows)):
        key=j^(j>>1)
        bit=key^old
        u,v,w=rows[bit.bit_length()-1]
        sign=1 if bit&key else -1
        a,b,c=a+sign*u,b+sign*v,c+sign*w
        yield a,b,c
        old=key


def split_exact(events, observations, *, base=0, item_limit=24, state_limit=4096, world_limit=8192):
    """Aggregate answer extrema for half-worlds, then join matching observations."""
    x,y=observations
    if (any(type(v) is not int for v in (x,y,base,item_limit,state_limit,world_limit)) or
            min(item_limit,state_limit,world_limit)<1):
        raise ValueError("integers and positive limits required")
    rows=tuple(events)
    if any(type(a) is not int or type(b) is not int or type(c) is not int for a,b,c in rows):
        raise ValueError("integer contributions required")
    if len(rows)>item_limit or (1<<(len(rows)//2))+(1<<((len(rows)+1)//2))>world_limit:
        return LedgerResult('unresolved',None,0,0)
    middle=len(rows)//2
    known={}
    visits=0
    for a,b,c in _worlds(rows[:middle]):
        visits+=1
        key=a,b
        if key in known:
            lo,hi=known[key]
            known[key]=min(lo,c),max(hi,c)
        else:
            if len(known)==state_limit:
                return LedgerResult('unresolved',None,state_limit,visits)
            known[key]=(c,c)
    peak=len(known)
    answer=None
    for a,b,c in _worlds(rows[middle:]):
        visits+=1
        hits=known.get((x-a,y-b))
        if hits is None:
            continue
        low,high=base+c+hits[0],base+c+hits[1]
        if answer is not None:
            low,high=min(low,answer[0]),max(high,answer[1])
        answer=low,high
    status='inconsistent' if answer is None else 'proved' if answer[0]==answer[1] else 'ambiguous'
    return LedgerResult(status,answer,peak,visits)
