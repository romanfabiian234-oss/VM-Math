"""Distinguish equivalence, each implication direction, and inequivalence."""
import argparse
import random
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from research_rational_sign_cells_v672 import sweep,canonical,includes,probes,required


def route(old,new,points):
    lost=next((x for a,b,x in zip(old,new,points) if a and not b),None)
    extra=next((x for a,b,x in zip(old,new,points) if b and not a),None)
    kind={(False,False):'equivalent',(False,True):'old_implies_new_only',
          (True,False):'new_implies_old_only',(True,True):'incomparable'}[lost is not None,extra is not None]
    return kind,lost,extra


def test(rng):
    roots=[F(rng.randint(-7,7),rng.randint(1,5)) for _ in range(7)]
    n=Counter(rng.choices(roots,k=rng.randint(1,5)))
    d=Counter(rng.choices(roots,k=rng.randint(0,3)))
    mult=Counter(rng.choices(roots,k=rng.randint(1,3)))
    scale=rng.choice((-1,1))
    coefficient=rng.choice((-1,1))
    original=rng.choice(('eq','ge','gt','lt','le'))
    reverse={'eq':'eq','ge':'le','gt':'lt','lt':'gt','le':'ge'}[original]
    holes=frozenset(rng.choices(roots,k=rng.randint(0,2)))
    total=sorted(set(n)|set(d)|set(mult)|set(holes))
    x=probes(total)
    lhs=canonical(*sweep(n,d,holes,scale,original))
    raw=canonical(*sweep(n+mult,d,holes,scale*coefficient,original))
    rev=canonical(*sweep(n+mult,d,holes,scale*coefficient,reverse))
    good=canonical(*sweep(mult,{},(),coefficient,'gt'))
    bad=canonical(*sweep(mult,{},(),coefficient,'lt'))
    zero=canonical(*sweep(mult,{},(),coefficient,'eq'))
    old=[includes(lhs,z) for z in x]; new=[includes(raw,z) for z in x]
    classification,lost,extra=route(old,new,x)
    branch=[(includes(good,z) and includes(raw,z)) or
            (includes(bad,z) and includes(rev,z)) or
            (includes(zero,z) and includes(lhs,z)) for z in x]
    direct_a=[]; direct_b=[]
    for z in x:
        if z in d or z in holes:
            direct_a.append(False);direct_b.append(False);continue
        a=F(scale); m=F(coefficient)
        for q,v in n.items(): a*=(z-q)**v
        for q,v in d.items(): a/=(z-q)**v
        for q,v in mult.items(): m*=(z-q)**v
        direct_a.append(required(a,original))
        direct_b.append(required(a*m,original))
    assert old==direct_a and new==direct_b and branch==direct_a
    assert (lost is None or direct_a[x.index(lost)] and not direct_b[x.index(lost)])
    assert (extra is None or direct_b[x.index(extra)] and not direct_a[x.index(extra)])
    return classification, len(x), any(includes(zero,z) and a for a,z in zip(old,x))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(674)
    n,need_zero=0,0
    kinds=Counter()
    for _ in range(1200):
        kind,probes_count,zero=test(rng)
        kinds[kind]+=1;n+=probes_count;need_zero+=zero
    assert len(kinds)==4
    atomic(a.out,dict(route='implication_direction_and_counterexample',
        exact_partition_fixtures=1200,checked_representatives=n,repaired_all_1200=True,
        zero_branch_contributed=need_zero,naive_multiplication_relation=dict(kinds)))


if __name__=='__main__':
    main()
