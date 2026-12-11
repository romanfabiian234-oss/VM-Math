"""Exact interval certificates for explicitly factored rational inequalities."""
import argparse
import random
import statistics
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import process_time_ns
from experiment_queue import atomic


def required(sign,op):
    return {'gt': sign>0,'ge': sign>=0,'lt': sign<0,'le': sign<=0,'eq': sign==0}[op]


def sweep(n,d,holes,scale,op):
    roots=sorted(set(n)|set(d)|set(holes))
    current=scale*(-1 if (sum(n.values())+sum(d.values()))%2 else 1)
    selected=[required(current,op)]
    for r in roots:
        if r in d or r in holes:
            selected.append(False)
        else:
            selected.append(required(0 if r in n else current,op))
        if (n.get(r,0)+d.get(r,0))%2:
            current=-current
        selected.append(required(current,op))
    return roots,selected


def probes(roots):
    if not roots:
        return [F(0)]
    out=[roots[0]-1]
    for i,r in enumerate(roots):
        out.extend([r, (r+roots[i+1])/2 if i+1<len(roots) else r+1])
    return out


def canonical(roots,picks):
    result=[]; i=0
    while i<len(picks):
        if not picks[i]:
            i+=1;continue
        j=i
        while j+1<len(picks) and picks[j+1]:
            j+=1
        left=roots[(i-1)//2] if i else None
        right=roots[j//2] if j<2*len(roots) else None
        result.append((left,right,i%2==1,j%2==1))
        i=j+1
    return result


def includes(intervals,x):
    for a,b,lc,rc in intervals:
        if (a is None or a<x or (lc and a==x)) and (b is None or x<b or (rc and b==x)):
            return True
    return False


def direct_product(x,n,d,holes,scale,op):
    if x in holes or x in d:
        return False
    a=F(scale); b=F(1)
    for r,k in n.items():
        a*=(x-r)**k
    for r,k in d.items():
        b*=(x-r)**k
    return required(a/b,op)


def direct_parity(x,n,d,holes,scale,op):
    if x in d or x in holes:
        return False
    if x in n:
        return required(0,op)
    exponent=sum(k for bag in (n,d) for r,k in bag.items() if r>x)
    return required(scale*(-1 if exponent%2 else 1),op)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(672)
    exact=isolated=original_hole_lost=0
    for _ in range(1700):
        pool=[F(rng.randint(-11,11),rng.randint(1,5)) for i in range(12)]
        n=Counter(rng.choices(pool,k=rng.randint(0,7)))
        d=Counter(rng.choices(pool,k=rng.randint(0,6)))
        holes=frozenset(rng.choices(pool,k=rng.randint(0,3)))
        scale=rng.choice((-1,0,1));op=rng.choice(('gt','ge','lt','le','eq'))
        rr,selected=sweep(n,d,holes,scale,op)
        intervals=canonical(rr,selected)
        pp=probes(rr)
        oracle=[direct_product(x,n,d,holes,scale,op) for x in pp]
        assert selected==oracle==[includes(intervals,x) for x in pp]
        exact+=len(pp)
        isolated+=sum(x is not None and x==y for x,y,_,_ in intervals)
        common=n&d
        mutated=canonical(*sweep(n-common,d-common,(),scale,op))
        original_hole_lost+=sum(not includes(intervals,x) and includes(mutated,x) for x in set(common)|holes)
    q=sweep({F(3):1},{F(-2):1},(),1,'ge')
    assert canonical(*q)==[(None,F(-2),False,False),(F(3),None,True,False)]
    n={F(i): 1+i%3 for i in range(0,650,2)}
    d={F(i): 1+i%4 for i in range(1,650,2)}
    pp=probes(sorted(set(n)|set(d))); run=[]; base=[]
    for _ in range(3):
        t=process_time_ns(); got=sweep(n,d,(),1,'ge')[1];run.append(process_time_ns()-t)
        t=process_time_ns(); expected=[direct_parity(x,n,d,(),1,'ge') for x in pp]
        base.append(process_time_ns()-t);assert got==expected
    atomic(a.out,dict(route='rational_sign_cell_certificate',fixtures=1700,exact_probes=exact,
        isolated_components=isolated,deleted_domain_hole_admissions=original_hole_lost,
        wide_breakpoints=650,wide_sweep_ns=statistics.median(run),wide_direct_parity_ns=statistics.median(base)))


if __name__=='__main__':
    main()
