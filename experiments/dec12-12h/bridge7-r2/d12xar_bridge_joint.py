"""Finite consistency of terminal observations, no posterior training.
World support is an integer bitset. A single listed role, when required,
is shared across the named group; counting always projects onto maps.
"""
import itertools,math
import d12xar_bridge_core as C
SIZE=len(C.MAPS)
ALL=(1<<SIZE)-1
def bits(test):
    return int(''.join('1' if test(m)else '0' for m in C.MAPS[::-1]),2)
def hit(dest,obs):
    """Observation (i,j,op,known offset,observed shifted terminal)."""
    if type(obs)is not tuple or len(obs)!=5 or any(type(x)is not int for x in obs):raise ValueError('bad observation')
    i,j,o,r,y=obs
    if any(x not in C.N for x in(i,j,r,y))or o not in(7,8,9):raise ValueError('outside carrier')
    add=C.operations(dest)['plus']
    return bits(lambda m:dest.transition(dest.transition(m[i],m[j],o),r,add)==y)
def intersect(rows):
    q=ALL
    for x in rows:q&=x
    return q
def union(rows):
    q=0
    for x in rows:q|=x
    return q
def roles(rows):
    """rows = observations × nonempty alternative readings, each a map mask."""
    if not rows or not rows[0]or any(len(x)!=len(rows[0])for x in rows):raise ValueError('rectangular, nonempty')
    if any(type(x)is not int or not 0<=x<=ALL for row in rows for x in row):raise ValueError('bad mask')
    shared=union(intersect(x)for x in zip(*rows))
    local=intersect(union(x)for x in rows)
    assert shared&local==shared
    return shared,local
def smallest_conflict(rows):
    """A cardinality-minimum unsatisfiable set of *observed* rows.
    Return None if satisfiable. Restrict exhaustive search to <= 12 rows.
    """
    if len(rows)>12:raise ValueError('certificate scope')
    if roles(rows)[0]:return None
    for n in range(1,len(rows)+1):
        for selected in itertools.combinations(range(len(rows)),n):
            if not roles([rows[k]for k in selected])[0]:return selected
    raise AssertionError('unsat search')
def loss(masklist,weights=None):
    """Per-observation marginal sum vs shared map NLL for supplied normalized q."""
    if weights is not None:
        if len(weights)!=SIZE or any(not math.isfinite(x)or x<0 for x in weights):raise ValueError('bad q')
        if abs(math.fsum(weights)-1)>1e-10:raise ValueError('unnormalized q')
    def nll(mask):
        p=mask.bit_count()/SIZE if weights is None else math.fsum(p for j,p in enumerate(weights)if mask>>j&1)
        return None if not p else -math.log(p)
    marg=[nll(x)for x in masklist];joint=intersect(masklist)
    return dict(rows=len(masklist),unique_support_masks=len(set(masklist)),worlds=joint.bit_count(),
        sum_nll=None if None in marg else math.fsum(marg),joint_nll=nll(joint))
def observations(source,rows):
    return [(*C.cell(source,x),z)for x,z in rows]
def check(source,dest,train):
    sub=C.operations(dest)['minus']
    reports={}
    for k in ('shift','redundant','full'):
        obs=observations(source,train[k])
        masks=[hit(dest,x)for x in obs[::7]]
        for j,x in enumerate(obs):
            if j%7:assert masks[j//7]==hit(dest,x)
        assert len(masks)==len(set(masks))
        doubled=[m for m in masks for _ in range(7)]
        a=loss(masks);b=loss(doubled)
        assert a['joint_nll']==b['joint_nll'] and math.isclose(a['sum_nll']*7,b['sum_nll'])
        reports[k]=dict(distinct=a,repeated=b)
    first=observations(source,train['shift'])[:2]
    i,j,o,r,y=first[0];assert o==sub and i!=j
    # Pull a different observation through the SAME pair of role orders.
    # Reverse the signed difference in the second presentation only.
    _,_,_,s,z=first[1]
    add=C.operations(dest)['plus']
    unshifted=dest.transition(z,s,sub)
    zero=dest.transition(s,s,sub)
    zrev=dest.transition(dest.transition(zero,unshifted,sub),s,add)
    assert zrev!=z
    def row(x):
        i,j,o,r,y=x
        return hit(dest,x),hit(dest,(j,i,o,r,y))
    a,b,c=row(first[0]),row(first[1]),row((i,j,o,s,zrev))
    assert a==b and a==tuple(reversed(c))
    assert all(h.bit_count()==840 for h in a)and not a[0]&a[1]
    shared,local=roles([a,b]);assert shared==local and shared.bit_count()==1680
    inconsistent,relaxed=roles([a,c]);assert not inconsistent and relaxed==shared
    assert smallest_conflict([a,c])==(0,1)
    assert smallest_conflict([a,b])is None
    assert smallest_conflict([a,(0,0),b])==(1,)
    # An incorrect but internally coherent sum can look uniquely identified.
    # Conversely, each wrong cycle closure contradicts the six path equations.
    dx=observations(source,train['redundant'])[::7]
    sx=observations(source,train['full'])[::7]
    assert dx[:6]==sx[:6]
    path=[hit(dest,q)for q in dx[:6]]
    closing={}
    for k,raw in [('cycle',dx[-1]),('chord',sx[-1])]:
        choices=[]
        for v in C.N:
            q=hit(dest,(*raw[:4],v));h=intersect(path+[q])
            cert=smallest_conflict([(m,)for m in path+[q]])
            if k=='chord':assert h.bit_count()==1
            elif v==raw[-1]:assert h.bit_count()==7
            else:assert h==0
            choices.append(dict(supplied=v==raw[-1],worlds=h.bit_count(),minimum_conflict=cert,alone=q.bit_count()))
        closing[k]=choices
    # Empty observation list: all maps possible; distinct from an impossible row.
    assert loss([])['worlds']==5040 and loss([0])['worlds']==0
    return dict(uniform=reports,coherent_shared=shared.bit_count(),
        opposite_shared=inconsistent.bit_count(),opposite_independent=relaxed.bit_count(),closing=closing)

