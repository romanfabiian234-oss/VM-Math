"""Signed exact three-slot functions: a nine-query positive-integer fingerprint.
Standalone formal study. A coordinate is either an exact signed integer or the
literal string 'undefined' for an arithmetic-domain failure. None = unobserved.
No natural labels or learned prediction.
"""
from itertools import permutations,combinations,product
from collections import Counter,defaultdict
from functools import lru_cache
import argparse,json,hashlib
from pathlib import Path

U='undefined'
I=(0,1,2)
P=tuple((*abc,u,v)for abc in permutations(I)for u,v in product(range(4),range(6)))
def cycle(x):return (x,x[1:]+x[:1],x[2:]+x[:2])
POSITIVE=cycle((4,12,48))+cycle((2,4,24))+cycle((12,6,36))
def op(x,y,t):
    if t==0:return x+y
    if t==1:return x-y
    if t==2:return x*y
    if t==3:return x//y if y and x%y==0 else U
    raise ValueError('operation')
def answer(p,x):
    i,j,k,u,v=p
    a=op(x[i],x[j],u)
    if a==U:return U
    if v<4:return op(a,x[k],v)
    return op(x[k],a,1 if v==4 else 3)

def algebra(p):
    """Sufficient equality rewrites, no division cancellation."""
    i,j,k,u,v=p
    if u in (0,1)and v in (0,1,4):
        a=[0]*3
        a[i]=-1 if v==4 else 1;a[j]=a[i]*(-1 if u else 1)
        a[k]=-1 if v==1 else 1
        return 'affine',tuple(a)
    if u==v==2:return 'triple',
    if u==3 and v==3:
        # (a/b)/c is defined iff bc != 0 and bc divides a.
        return 'reciprocal',i
    if u==2 and v==5:return 'reciprocal',k
    if u in (0,2):i,j=sorted((i,j))
    return 'ordered',i,j,k,u,v

def hist(codes):
    return Counter(sum(a!=b for a,b in zip(v,w,strict=True))for v,w in combinations(codes,2))
def rank(v,x):
    return (-2,)if v==U else((v>0)-(v<0),sum(z<v for z in x),x.count(v))
def build(worlds):
    groups=defaultdict(list)
    for p in P:groups[algebra(p)].append(p)
    assert len(P)==144 and len(groups)==80
    book={}
    for aliases in groups.values():
        codes={tuple(answer(p,x)for x in worlds)for p in aliases}
        assert len(codes)==1
        book[tuple(aliases)]=codes.pop()
    return book
@lru_cache(None)
def book():return tuple(build(POSITIVE).items())
def decode(obs,max_errors=0):
    """Every compatible class, each itself an ordered tuple of alias programs.
    Trust a unique answer only under the declared maximum substitution count.
    """
    if type(obs)is not tuple or len(obs)!=9:raise ValueError('word')
    if type(max_errors)is not int or not 0<=max_errors<=9:raise ValueError('budget')
    if any(not(x is None or type(x)is int or(type(x)is str and x==U))for x in obs):
        raise ValueError('response')
    compatible=tuple(g for g,col in book()if sum(a is not None and a!=b for a,b in zip(obs,col))<=max_errors)
    return ('inconsistent'if not compatible else'unique'if len(compatible)==1 else'ambiguous'),compatible

def split_pairs():
    facts=[]
    for i in I:
        j,k=[v for v in I if v!=i]
        facts.append(((j,i,k,3,2),(k,i,j,3,2)))
        facts.append(((i,k,j,3,5),(i,j,k,3,5)))
    assert len(set(algebra(p)for row in facts for p in row))==12
    return facts

def positive_lower():
    """Every strict 3-node divisibility poset splits <=2 of six fixed pairs.
    The reverse chart additionally needs product divisibility, which may
    suppress but never create a split at an equal in-degree flag.
    """
    edges=tuple(permutations(I,2))
    rows=Counter()
    for assignment in product((0,1),repeat=6):
        E={e for e,v in zip(edges,assignment)if v}
        if any((j,i)in E for i,j in E):continue
        if any((i,j)in E and(j,k)in E and(i,k)not in E for i,j,k in permutations(I)):continue
        n=sum(int(sum(i==a for a,b in E)==1)+int(sum(i==b for a,b in E)==1)for i in I)
        rows[n]+=1
    assert sum(rows.values())==19 and max(rows)==2
    # Unrestricted signed queries: five functions evaluating x0*x1/x2
    # produce at most 2 distinct observables per input. Padding length to
    # five, then appending parity, raises distance >=3 to >=4 at length 6.
    assert 4*10>6*(2*3)
    return dict(strict_posets=dict(rows),splits_per_query=max(rows),obligations=6*3,
       positive_lower=9,arbitrary_signed_lower_via_parity=6)
def report(worlds=POSITIVE):
    code=build(worlds);rows=list(code.values());counts=hist(rows)
    ranked=hist([tuple(rank(v,x)for x,v in zip(worlds,row))for row in rows])
    signs=hist([tuple(U if v==U else(v>0)-(v<0)for v in row)for row in rows])
    return dict(worlds=worlds,exact=dict(counts),rank=dict(ranked),sign=dict(signs))
def verify():
    base=report()
    assert min(base['exact'])==3 and sum(base['exact'].values())==3160
    assert len(POSITIVE)==len(set(POSITIVE))==9
    facts=split_pairs()
    matrix=[[int(answer(a,x)!=answer(b,x))for a,b in facts]for x in POSITIVE]
    assert all(sum(row)==2 for row in matrix)
    assert all(sum(col)==3 for col in zip(*matrix))
    alphabets=[set(col)for col in zip(*(v for g,v in book()))]
    corrected=erased=mixed=without_undefined=0
    for g,obs in book():
        assert decode(obs)==('unique',(g,))
        if len(decode(tuple(None if y==U else y for y in obs))[1])>1:without_undefined+=1
        for i,x in enumerate(obs):
            # One additional never-seen integer represents every outside
            # response: all such symbols disagree with all words here.
            unseen=1+max([abs(v)for v in alphabets[i]if v!=U]+[0])
            for value in (alphabets[i]|{unseen})-{x}:
                changed=obs[:i]+(value,)+obs[i+1:]
                assert decode(changed,1)==('unique',(g,))
                corrected+=1
        for i,j in combinations(range(9),2):
            incomplete=tuple(None if k in (i,j)else v for k,v in enumerate(obs))
            assert decode(incomplete,0)==('unique',(g,))
            erased+=1
    for (g,row),(h,col)in combinations(book(),2):
        diff=[k for k,(a,b)in enumerate(zip(row,col))if a!=b]
        if len(diff)!=3:continue
        i,j,k=diff
        three=tuple(None if q in diff else u for q,u in enumerate(row))
        assert decode(three)[0]=='ambiguous'
        two=tuple(col[q]if q in (i,j)else u for q,u in enumerate(row))
        assert decode(two,1)==('unique',(h,))
        assert decode(two,2)[0]=='ambiguous'
        partial=tuple(None if t==i else col[t]if t==j else u for t,u in enumerate(row))
        assert decode(partial,1)[0]=='ambiguous';mixed+=1
    assert mixed==base['exact'][3]
    assert decode((None,)*9)[0]=='ambiguous'and len(decode((None,)*9)[1])==80
    assert decode((10**30,)*9)[0]=='inconsistent'
    bad=[((0,)*8,0),((True,)*9,1),((0,)*9,False),((1.0,)*9,1),((U,)*9,-1),(['undefined']*9,0)]
    for obs,n in bad:
        try:decode(obs,n)
        except ValueError:pass
        else:raise AssertionError('invalid observation')
    return dict(route='ordered-exact-nine',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bound=positive_lower(),fingerprints=base,alphabet_sizes=list(map(len,alphabets)),tight_matrix=matrix,
        single_substitutions=corrected,paired_erasures=erased,mixed_counterexamples=mixed,
        lost_when_undefined_is_missing=without_undefined,invalid_rejected=len(bad))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    result=verify()
    if a.out:
        with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=1)
    else:print(json.dumps(result))

