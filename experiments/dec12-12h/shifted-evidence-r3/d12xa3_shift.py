"""SG4 small exact reference: arbitrary known center shifts. Not the centered DG3 solver.
Ordered positive unequal coefficients u>v; all sign assignments and no parallel pairs.
"""
def validate(n,E):
    if type(n)is not int or not 2<=n<=12 or type(E)is not tuple or len(E)>n*(n-1)//2:raise ValueError('size')
    seen=set()
    for x in E:
        if type(x)is not tuple or len(x)!=6 or any(type(a)is not int for a in x):raise ValueError('integer edge')
        i,j,u,v,A,c=x
        if not (0<=i<j<n and 0<v<u<2**32 and abs(A)<2**32 and 0<=c<2**32 and (i,j)not in seen):raise ValueError('domain')
        seen.add((i,j))

def guard(i,j,u,v,A,c):
    # For ambiguous noncentered edges: (outside pivot, inside target, hiding sign).
    if abs(A)==v:return j,i,1 if A>0 else -1
    if abs(A)==u:return i,j,-1 if A>0 else 1
    return None

def cuts(n,E):
    """Precompute invisible edge masks for all nonempty flip sets S in ascending order."""
    validate(n,E);rules=[]
    for S in range(1,1<<n):
        count=both=0;groups={}
        for p,x in enumerate(E):
            i,j,u,v,A,c=x
            a=S>>i&1;b=S>>j&1
            if not(a or b):continue
            count+=1
            if a and b:
                if A==0:both|=1<<p
                continue
            event=guard(*x)
            if not event:continue
            outside,target,sign=event
            if not S>>outside&1:
                groups.setdefault(outside,[0,0])[sign>0]|=1<<p
        rules.append((count,both,tuple((pivot,*row)for pivot,row in sorted(groups.items()))))
    return tuple(rules)

def worst(rule,directed):
    """Exact minimum over sign states for a fixed nonempty flip set.
    Returns (distance, baseline sign bitset; 1 means +1).
    """
    count,both,groups=rule
    y=~directed
    d=count-(y&both).bit_count();signs=0
    for j,L,R in groups:
        l=(L&y).bit_count();r=(R&y).bit_count()
        d-=max(l,r)
        if r>l:signs|=1<<j
    return d,signs

def distance(n,E,directed):
    """Return (minimum distance, flip set, minimizing sign bitset)."""
    rules=cuts(n,E)
    if type(directed)is not int or directed<0 or directed.bit_length()>len(E):raise ValueError('direction mask')
    return min((d,S,x)for S,r in enumerate(rules,1) for d,x in [worst(r,directed)])

def simple_requirements(n,E):
    """Necessary and sufficient k=1 requirements: touch each edge set once.
    Zero in the tuple denotes an impossible requirement. Empty tuple needs nothing.
    """
    validate(n,E)
    labels=list(range(n));exposed=set()
    for i,j,u,v,A,c in E:
        if A==0:
            old,new=labels[i],labels[j]
            labels=[new if a==old else a for a in labels]
        else:
            g=guard(i,j,u,v,A,c)
            if g:exposed.add(g[0])
            else:exposed.update((i,j))
    needed=[]
    for z in sorted(set(labels)-{labels[t]for t in exposed}):
        touching=0;required={}
        for p,row in enumerate(E):
            i,j,u,v,A,c=row
            if z not in (labels[i],labels[j]):continue
            touching|=1<<p
            if A:
                pivot,target,h=guard(*row)
                assert labels[target]==z and labels[pivot]!=z
                if required.setdefault(pivot,h)!=h:break
        else:
            assert not any(touching&mask for mask in needed)
            needed.append(touching)
    return tuple(needed)
