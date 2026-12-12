"""RC1 typed pair compatibility by 2-CNF. No counting or probabilistic interpretation.
A logical observation (possibly several clauses) is omitted as a whole.
"""

def _clauses(n,rows):
    if type(n)is not int or not 2<=n<=64 or type(rows)is not tuple or len(rows)>256:
        raise ValueError('bounded frame')
    seen=set();groups=[]
    for t,row in enumerate(rows):
        if type(row)is not tuple or len(row)!=7 or any(type(a)is not int for a in row[:5]):
            raise ValueError('plain integer roles')
        i,j,u,v,A,signed,y=row
        key=(min(i,j),max(i,j))
        if (not 0<=i<n or not 0<=j<n or i==j or key in seen or
            not 0<=u<2**32 or not 0<=v<2**32 or not abs(A)<2**32 or
            type(signed)is not bool or (y is not None and (type(y)is not int or abs(y)>=2**64))):
            raise ValueError('unordered pair, coefficient or response')
        seen.add(key)
        if y is None:continue
        forbidden=[]
        for s in (-1,1):
            for r in (-1,1):
                d=A+s*u-r*v
                if (d if signed else abs(d))!=y:
                    # literals 2*i (= negative), 2*i+1 (= positive); xor 1 negates
                    forbidden.append((2*i+int(s==1),2*j+int(r==1)))
        groups.append((t,tuple(forbidden)))
    return groups

def _project(n,groups,drop):
    """Return one bit per attainable literal, or zero if infeasible."""
    reach=[1<<i for i in range(2*n)]
    for t,group in groups:
        if t==drop:continue
        for a,b in group:
            reach[a]|=1<<(b^1)
            reach[b]|=1<<(a^1)
    # Warshall closure on implication edges, with a row packed into each integer.
    for k in range(2*n):
        bit=1<<k;neighbors=reach[k]
        for t,r in enumerate(reach):
            if r&bit:reach[t]=r|neighbors
    possible=0
    for i in range(0,2*n,2):
        lo=not (reach[i]>>(i+1)&1)
        hi=not (reach[i+1]>>i&1)
        if not(lo or hi):return 0
        possible|=(int(lo)+2*int(hi))<<i
    return possible

def solve(n,rows,errors=1):
    """Which signs are forced by all in-budget assignments? Missing y=None is ignored.
    An essential omission is returned only for one unavoidable erroneous record.
    Unforced signs are not generally independent. No model counts are returned.
    """
    if type(errors)is not int or errors not in (0,1):raise ValueError('errors')
    groups=_clauses(n,rows)
    clean=_project(n,groups,None);possible=clean
    alternatives=[]
    if errors:
        for i,_ in groups:
            p=_project(n,groups,i)
            if p:alternatives.append(i)
            possible|=p
    if not possible:return dict(status='inconsistent',forced=None,witness=None,essential_omission=None)
    signs=tuple({1:-1,2:1,3:None}[(possible>>(2*i))&3]for i in range(n))
    unique=None not in signs
    drop=alternatives[0]if not clean and len(alternatives)==1 else None
    return dict(status='unique' if unique else 'ambiguous',forced=signs,
                witness=signs if unique else None,essential_omission=drop)
