"""Separate guaranteed event, disjoint-pair guarantee, and sampling probability."""
import argparse
import itertools
import random
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
from experiment_queue import atomic
from research_overlap_packing_v663 import threshold, subsets


def probability(pop, goals, k):
    n = sum(c for _, c in pop)
    if not 0 <= k <= n:
        return None
    if min(goals) == 0:
        return Fraction(1)
    d = {((0,) * len(goals), 0): 1}
    for m, count in pop:
        nd = defaultdict(int)
        for (loads, used), ways in d.items():
            for x in range(min(k-used, count)+1):
                levels = tuple(l + (x if m & (1<<i) else 0) for i,l in enumerate(loads))
                if all(l < r for l,r in zip(levels,goals)):
                    nd[levels,used+x] += ways * comb(count,x)
        d = nd
    return 1 - Fraction(sum(w for (_, used),w in d.items() if used==k),comb(n,k))


def pair_guarantee(pop, pairs):
    if pairs == 0:
        return 0
    if sum(n//2 for n in pop) < pairs:
        return None
    budget = pairs-1
    gain2 = sum((n-1)//2 for n in pop if n)
    gain1 = sum(n>0 and n%2==0 for n in pop)
    return sum(n>0 for n in pop) + 2*min(budget,gain2) + min(max(budget-gain2,0),gain1) + 1


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(664)
    exact=agree=pair_count=pair_scope_difference=0
    for _ in range(460):
        goals=tuple(rng.randrange(5) for _ in range(rng.randint(1,4)))
        items=[rng.randrange(1 << len(goals)) for _ in range(rng.randrange(10))]
        pop=tuple(sorted(Counter(items).items()))
        stats=Counter()
        for selection in subsets(pop):
            counts=[sum(bool(m & (1<<i)) for m in selection) for i in range(len(goals))]
            stats[len(selection)]+=any(c>=r for c,r in zip(counts,goals))
        expected=next((k for k in range(len(items)+1) if stats[k]==comb(len(items),k)),None)
        assert expected==threshold(pop,goals)[0]
        agree+=1
        for k in range(len(items)+1):
            assert probability(pop,goals,k)==Fraction(stats[k],comb(len(items),k))
            exact+=1
    for _ in range(1700):
        counts=tuple(rng.randrange(6) for _ in range(rng.randint(1,4)))
        pairs=rng.randrange(6)
        adverse=[sum(x) for x in itertools.product(*(range(c+1) for c in counts))
                 if sum(q//2 for q in x)<pairs]
        expected=max(adverse,default=-1)+1
        if expected>sum(counts):
            expected=None
        assert pair_guarantee(counts,pairs)==expected
        single_class=threshold(tuple((1<<i,n) for i,n in enumerate(counts)),(2*pairs,)*len(counts))[0]
        pair_scope_difference+=single_class!=expected
        pair_count+=1
    # Human-source cross-checks with manually supplied types, not a parser test.
    mit=threshold(((1,1),(2,1),(4,2)),(2,2,2))[0] # arbitrary feasible population
    assert mit==4
    texas=[pair_guarantee((10,10),1),pair_guarantee((10,10),2),
           threshold(((1,10),(0,10)),(2,))[0]]
    berk=probability(((1,6),(2,4)),(2,2),2)
    assert texas==[3,5,12] and berk==Fraction(7,15)
    assert threshold(((1,6),(2,4)),(2,2))[0]==3
    atomic(a.out,dict(route='guarantee_vs_sampling_probability',
        labeled_subset_probability_cross_checks=exact,
        first_probability_one_matches_packing=agree,
        disjoint_pair_enumeration_checks=pair_count,
        disjoint_pairs_not_same_class_cases=pair_scope_difference,
        human_typed_cross_checks=dict(mit_three_color_example=mit,ut_austin=texas,
            berkeley_probability=str(berk),berkeley_guarantee_counterfactual=3)))


if __name__=='__main__':
    main()
