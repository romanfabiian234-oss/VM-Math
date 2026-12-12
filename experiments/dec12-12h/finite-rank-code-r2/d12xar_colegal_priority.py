"""Conditional *numerical* stability is weaker than function stability.

Every decision here is either symbolic, supported by a concrete witness,
or explicitly unknown. No assumptions about natural-language semantics.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations,permutations
from functools import lru_cache
from pathlib import Path
import argparse,json
import d12xar_colegal_static as S
E=S.E;Q=S.Q
represent={}
for i,k in enumerate(S.KEYS):represent.setdefault(k,i)
REPS=tuple(represent.values())
assert len(REPS)==80
def rep(i):return represent[S.KEYS[i]]
def pair(i,j):return tuple(sorted((rep(i),rep(j))))
def inverse(k):
    if len(k)==2:a,b=k;b=((b,1),)
    else:_,a,b=k
    s=1 if a[0][1]>0 else -1
    a,b=tuple((i,j*s)for i,j in a),tuple((i,j*s)for i,j in b)
    if len(a)==1 and a[0][1]==1:return b,a[0][0]
    return ('polynomial_denominator',b,a)
@lru_cache(1)
def sum_splits():
    # If c/(a+b) and b/(c-a) are both integers, c>=a+b implies
    # c-a>=b>0 and the second exactness gives b>=c-a. Thus c=a+b
    # and both outputs are 1. This is NOT a global rational identity.
    aliases=set()
    for a,b,c in permutations(range(3)):
        u=S.PLANS.index((a,b,c,0,5));v=S.PLANS.index((c,a,b,1,5))
        aliases.add(pair(u,v))
    return frozenset(aliases)

def guaranteed(i,j):
    """Does legality of i imply legality of j? Sufficient rules only."""
    p,q=S.PLANS[i],S.PLANS[j]
    a,b,c,u,v=p
    if E.domain_key(p)==E.domain_key(q)or E.domain_key(q)==('all_integers',):return True
    # If a*b divides c then each factor divides c, not conversely.
    if v==5 and u==2:
        for factor in (a,b):
            other=3-factor-c
            if E.domain_key(q)==E.domain_key((c,factor,other,3,0)):return True
    # A polynomial over a single variable denominator: c|ab.
    # Exact b|a in (a/b)*c implies b|(a*c).
    # Exact c/(a/b) requires a|(b*c); preserve the stronger domain of p.
    if E.rational_key(p)==E.rational_key(q)and u==3 and v in (2,5)and q[3:]==(2,3):return True
    return False

@lru_cache(1)
def atlas():
    # For every rational pair we use a proof of identity on the overlap
    # or a legal unequal witness. Exact integer reciprocal pairs must
    # both give +1 or both give -1 wherever both are defined.
    shared=S.coverage();proved={};todo=set()
    r={i:E.rational_key(S.PLANS[i])for i in REPS}
    for i,j in combinations(REPS,2):
        if shared[i][j]is None:reason='disjoint'
        elif r[i]==r[j]:reason='same_rational'
        elif (i,j) in sum_splits():reason='sum_split'
        elif inverse(r[i])==r[j]:
            assert inverse(r[j])==r[i]
            reason='reciprocal'
        else:todo.add((i,j));continue
        proved[i,j]=(reason,None)
    def inspect(x):
        ys={i:Q.value(S.PLANS[i],x)for i in REPS}
        for i,j in tuple(todo):
            if ys[i]is not None and ys[j]is not None and ys[i]!=ys[j]:
                proved[i,j]=('separator',x);todo.remove((i,j))
    for x in sorted(set(w for row in shared for w in row if w)):inspect(x)
    for x in permutations(range(1,21),3):
        if not todo:break
        inspect(x)
    for k in todo:proved[k]=('unknown',None)
    assert len(proved)==3160
    return tuple((i,j,*proved[i,j])for i,j in sorted(proved))
@lru_cache(1)
def lookup():return {(i,j):(status,x)for i,j,status,x in atlas()}
def certify(x,z,*,reference=None):
    """Result concerns this fixed ranking on the reference-defined domain."""
    x=S._triple(x);z=S._scores(z);d=S.certify(x,z,reference=reference)
    i=S.PLANS.index(d['reference']);r=rep(i)
    if d['stable']:return dict(status='function_stable')
    worlds={x,tuple(d['witness'])};uncertain=False;guards=[]
    for j in sorted(range(144),key=z.__getitem__,reverse=True):
        if rep(j)==r:break
        why,w=lookup()[pair(i,j)]
        if why in ('same_rational','reciprocal','sum_split'):
            if guaranteed(i,j):break
            guards.append(j)
            continue
        # An otherwise dangerous path cannot win on ANY common world
        # if its own definedness implies a higher safe alias is legal.
        if any(guaranteed(j,t)for t in guards):continue
        if why=='unknown':uncertain=True
        if why=='separator':worlds.add(w);uncertain=True
    if not uncertain:return dict(status='proved_numeric_only')
    for w in sorted(worlds):
        chosen=S.chosen(w,z)
        a,b=Q.value(S.PLANS[i],w),Q.value(S.PLANS[chosen],w)
        assert a is not None and b is not None
        if a!=b:return dict(status='unstable',witness=w,challenger=S.PLANS[chosen],reference_value=a,other_value=b)
    # Pairwise disagreement alone is not enough: a higher path can block it.
    return dict(status='unknown')
def run():
    counts=Counter();overlap=Counter()
    assert len(sum_splits())==6
    for i,j,status,x in atlas():
        counts[status]+=1
        if status in ('separator','disjoint','unknown'):continue
        for y in permutations(range(1,11),3):
            a,b=(Q.value(S.PLANS[q],y)for q in (i,j))
            if a is None or b is None:continue
            assert a==b
            if status=='reciprocal':assert abs(a)==1
            if status=='sum_split':assert a==1
            overlap[status]+=1
    # Exhaustively force a two-way contest in both directions for each pair.
    verified=Counter();coverage=S.coverage()
    for i,j,mode,x in atlas():
        for a,b in [(i,j),(j,i)]:
            z=[0]*144;z[a]=1;z[b]=2
            c=certify(coverage[a][a],z,reference=S.PLANS[a])['status']
            if mode!='unknown':
                assert c==dict(disjoint='function_stable',same_rational='proved_numeric_only',
                    reciprocal='proved_numeric_only',sum_split='proved_numeric_only',separator='unstable')[mode]
            verified[c]+=1
    # Adversarial triple of competitors: blocker (c/b)*a, threat
    # c/(a*b), and weaker-domain fallback (a*c)/b. Without the
    # blocker there is a separator, with it the answer is stable.
    x=(2,4,8);p=(1,0,2,3,5);z=[0]*144
    for plan,score in (((2,1,0,3,2),3),((0,1,2,2,5),2),((0,2,1,2,3),1)):z[S.PLANS.index(plan)]=score
    assert certify(x,z,reference=p)['status']=='proved_numeric_only'
    z[S.PLANS.index((2,1,0,3,2))]=0
    assert certify(x,z,reference=p)['status']=='unstable'
    implications=0
    for i in REPS:
        for j in REPS:
            if not guaranteed(i,j):continue
            for w in permutations(range(1,9),3):
                if Q.value(S.PLANS[i],w)is not None:
                    assert Q.value(S.PLANS[j],w)is not None;implications+=1
    return dict(implication_stress=implications,route='conditional_numeric_priority',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        classes=len(REPS),pairs=counts,overlap_stress=overlap,forced_priority=verified,
        atlas_sha=sha256(json.dumps(atlas(),separators=(',',':')).encode()).hexdigest(),
        limits='Exactly the fixed-score signed-three scope of colegal_static. Symbolic stability / witnessed instability / otherwise unknown. Pairwise coverage alone does not prove whole-ranking instability. No language or training claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=run()
    with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2)
