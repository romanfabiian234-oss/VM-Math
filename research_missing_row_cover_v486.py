"""Conditional/robust set cover with explicitly independent missing directed edges."""
import argparse
from itertools import combinations,product
from functools import lru_cache
from pathlib import Path
from random import Random
from experiment_queue import atomic

def brute(masks,n):
    full=(1<<n)-1
    for k in range(len(masks)+1):
        options=[]
        for c in combinations(range(len(masks)),k):
            m=0
            for i in c:m|=masks[i]
            if m==full:options.append(c)
        if options:return k,tuple(options)
    return None,()

def memo(masks,n):
    full=(1<<n)-1
    @lru_cache(None)
    def take(m):
        if m==full:return (0,())
        uncovered=full^m
        # Certificate search branches only on centers that cover a still-unserved city.
        h=uncovered&-uncovered
        options=[]
        for i,s in enumerate(masks):
            if m&s==s or not s&h:continue
            count,path=take(m|s)
            if count is not None:options.append((count+1,tuple(sorted((i,*path)))))
        return min(options) if options else (None,())
    k,p=take(0)
    return k,p,take.cache_info().currsize

def mask(*values):return sum(1<<v for v in values)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    # Rows are zero-based. The sixth row is missing under the literal repeated-label reading.
    given=(mask(0,1),mask(0,1,5),mask(2,3),mask(2,3,4),mask(3,4,5))
    symmetry_imputation=mask(1,4,5)
    optimistic_last=(1<<6)-1;guaranteed_last=mask(5)
    fixed=brute((*given,symmetry_imputation),6)
    best=brute((*given,optimistic_last),6)
    safe=brute((*given,guaranteed_last),6)
    assert fixed[0]==safe[0]==2 and best[0]==1
    assert (1,3) in fixed[1] and (1,3) in safe[1]
    # Either interpretation of the conflicting fifth row still certifies the same two-center plan.
    alternative_fifth=mask(1,4,5)
    assert (1,3) in brute((*given[:4],alternative_fifth,guaranteed_last),6)[1]
    assert all(memo(ms,6)[0]==brute(ms,6)[0] for ms in [(*given,symmetry_imputation),(*given,optimistic_last),(*given,guaranteed_last)])
    rng=Random(486);num=0;mixed=0
    for g in range(700):
        n=rng.randrange(2,8);size=rng.randrange(2,9)
        low=[rng.randrange(1<<n) for j in range(size)]
        high=low[:];unknown=[]
        all_choices=[(i,x) for i,x in product(range(size),range(n)) if not low[i]&(1<<x)]
        for i,x in rng.sample(all_choices,min(len(all_choices),rng.randint(0,4))):
            unknown.append((i,x));high[i]|=1<<x
        allanswers=[]
        for completion in product((False,True),repeat=len(unknown)):
            mats=low[:]
            for flag,(i,x) in zip(completion,unknown):
                if flag:mats[i]|=1<<x
            answer=brute(mats,n)[0]
            assert memo(mats,n)[0]==answer
            allanswers.append(float('inf') if answer is None else answer);num+=1
        bv=brute(high,n)[0];rv=brute(low,n)[0]
        sim=lambda k:float('inf') if k is None else k
        assert min(allanswers)==sim(bv) and max(allanswers)==sim(rv)
        mixed+=len(set(allanswers))>1
    atomic(a.out,dict(route='conditional_graph_feasibility_exact',held_case='optibench_20',
       with_explicit_symmetric_completion=fixed[0],under_independent_missing_directed_row_possible_minimum=best[0],
       under_independent_missing_directed_row_guaranteed_minimum=safe[0],one_based_common_witness=[2,4],
       authored_control_families=700,direct_completions_checked=num,outcome_varies_across_completions=mixed,
       notes='Symmetry or corrected row provenance was not explicit; compare scoped assumptions. Universal and existential coverage are distinct. Independence of unknown edges is an explicit mathematical branch.'))
if __name__=='__main__':main()
