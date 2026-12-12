"""RC1 pair queries: exact joint support under the SAME one-omission model.
A requested expression is evaluated after projection and never added as evidence.
"""
import d12xa3_role_compat as R

def _closure(n,groups,drop):
    # One reachability bitset per signed literal.
    graph=[1<<i for i in range(2*n)]
    for t,forbidden in groups:
        if t!=drop:
            for a,b in forbidden:
                graph[a]|=1<<(b^1)
                graph[b]|=1<<(a^1)
    for k in range(2*n):
        mask=1<<k
        neighbors=graph[k]
        for j,bits in enumerate(graph):
            if bits&mask:graph[j]|=neighbors
    for k in range(0,2*n,2):
        if (graph[k]>>(k+1))&1 and (graph[k+1]>>k)&1:return None
    return tuple(graph)

def _frames(n,rows,errors):
    if type(errors)is not int or errors not in (0,1):raise ValueError('errors')
    groups=R._clauses(n,rows)
    drops=[None]+([t for t,_ in groups]if errors else [])
    out=[]
    for d in drops:
        frame=_closure(n,groups,d)
        if frame is not None:out.append((d,frame))
    return out

def _same(frame,i,j):
    # In an already satisfiable formula, a first pin p is legal iff p !-> not p.
    # Under that pin q is legal iff q !-> not q and p !-> not q originally.
    out=set()
    for p in (2*i,2*i+1):
        if (frame[p]>>(p^1))&1:continue
        for q in (2*j,2*j+1):
            if (frame[q]>>(q^1))&1 or (frame[p]>>(q^1))&1:continue
            out.add((1 if p&1 else -1,1 if q&1 else -1))
    return out

def _target(n,target):
    if type(target)is not tuple or len(target)!=6:raise ValueError('target')
    # Same coefficient, endpoint and direction checks; no answer or repeated-pair check
    # against observations. This is a requested expression, not another observation.
    R._clauses(n,(target+(None,),))

def _return(pairs,target):
    _,_,u,v,A,d=target
    signs=tuple(sorted(pairs));vals=set()
    for x,y in signs:
        z=A+x*u-y*v
        vals.add(z if d else abs(z))
    return dict(status='inconsistent' if not vals else 'certain' if len(vals)==1 else 'uncertain',
        pairs=signs,values=tuple(sorted(vals)),role_certain=len(signs)==1,
        neither_forced=len({x for x,y in signs})==len({y for x,y in signs})==2)

def query(n,rows,target,errors=1):
    """Exact pair and numeric support, not frequencies, counts or independent endpoint sets.
    target=(i,j,u,v,A,directed); all inputs trusted only within the stated context.
    """
    frames=_frames(n,rows,errors)
    _target(n,target)
    actual=set()
    for _,frame in frames:actual.update(_same(frame,target[0],target[1]))
    return _return(actual,target)
