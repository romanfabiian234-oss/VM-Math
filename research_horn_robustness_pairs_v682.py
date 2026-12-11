"""Find minimal two-rule cuts, including duplicate-rule and alternate-proof cases."""
import argparse
from collections import deque
from itertools import combinations
from pathlib import Path
import random
from experiment_queue import atomic
from research_horn_parallel_deletions_v681 import boolean,bit_closure,index


def parallel(n,clauses,e,scenarios):
    m=len(scenarios);ALL=(1<<m)-1
    avail=[ALL]*len(clauses)
    for b,(i,j) in enumerate(scenarios):
        mask=~(1<<b);avail[i]&=mask;avail[j]&=mask
    have=[0]*n
    q=deque(range(len(clauses))); pending=set(q)
    while q:
        k=q.popleft();pending.remove(k)
        pre,head=clauses[k]
        value=avail[k]
        for p in pre:
            value&=have[p]
        if value&~have[head]:
            have[head]|=value
            for job in e[head]:
                if job not in pending:
                    q.append(job);pending.add(job)
    return have


def check(n,c,g):
    ed=index(n,c)
    base=boolean(c,ed)
    if g not in base:
        return None
    bit=bit_closure(n,c,ed)[g]
    singles=[i for i in range(len(c)) if bit&(1<<i)]
    combinations_safe=list(combinations(singles,2))
    have=parallel(n,c,ed,combinations_safe)[g]
    cuts=[]
    for bit,(i,j) in enumerate(combinations_safe):
        rem=[z for k,z in enumerate(c) if k not in (i,j)]
        ans=g in boolean(rem,index(n,rem))
        assert bool(have&(1<<bit))==ans
        if not ans:
            cuts.append((i,j))
    return singles,combinations_safe,cuts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(682)
    cases=fully_single_resilient=misclassified=pair_count=cut_count=0
    for _ in range(110):
        n=rng.randrange(4,19);g=rng.randrange(n)
        cl=[((),0),((),1),((0,),g),((1,),g)]
        for j in range(rng.randrange(3,21)):
            cl.append((tuple(sorted(rng.sample(range(n),rng.randrange(4)))),rng.randrange(n)))
        rng.shuffle(cl)
        safe,pairs,cuts=check(n,cl,g)
        cases+=1;pair_count+=len(pairs);cut_count+=len(cuts)
        fully_single_resilient+=len(safe)==len(cl)
        misclassified+=len(safe)==len(cl) and bool(cuts)
    fixture=[((),0),((),1),((0,),2),((1,),2)]
    safe,pairs,cuts=check(3,fixture,2)
    assert safe==[0,1,2,3] and cuts==[(0,1),(0,3),(1,2),(2,3)]
    fixture2=[((),0),((),0)]
    assert check(1,fixture2,0)[2]==[(0,1)]
    atomic(a.out,dict(route='horn_two_rule_minimal_cuts',graphs=cases,checked_safe_single_pairs=pair_count,
        minimal_pair_cuts=cut_count,robust_all_single=fully_single_resilient,
        robust_single_but_not_two=misclassified,explicit_alternative_path_cuts=4,duplicate_clause_fixture=True))
if __name__=='__main__':main()
