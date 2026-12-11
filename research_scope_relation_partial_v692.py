"""Check two quantified contracts on partial incidence matrices with row quotas."""
import argparse
from collections import Counter
from itertools import product
from random import Random
from pathlib import Path
from experiment_queue import atomic


def fast(board, quotas):
    cols=len(board[0])
    choices=[];need=[];maxadd=[];fixed=[]
    for row,(lo,hi) in zip(board,quotas):
        opt={j for j,b in enumerate(row) if b==2}
        ones=sum(b==1 for b in row)
        n=max(0,lo-ones);m=min(len(opt),hi-ones)
        if n>m:return None
        choices.append(opt);need.append(n);maxadd.append(m);fixed.append(ones)
    local_exists=all(o+m>0 for o,m in zip(fixed,maxadd))
    local_always=all(o+n>0 for o,n in zip(fixed,need))
    eligible=[j for j in range(cols) if all(row[j]!=0 for row in board)]
    common_exists=any(all(row[j]==1 or m>0 for row,m in zip(board,maxadd)) for j in eligible)
    # To destroy every candidate shared column, assign it one omitted optional
    # cell in a row with sufficient omission capacity. Need is a lower bound
    # on retained optional cells; each row can then complete independently.
    capacities=[len(x)-n for x,n in zip(choices,need)]
    slots=[i for i,t in enumerate(capacities) for _ in range(min(t,len(eligible)))]
    match={}
    def augment(col,seen):
        for k,r in enumerate(slots):
            if k in seen or col not in choices[r]:
                continue
            seen.add(k)
            if k not in match or augment(match[k],seen):
                match[k]=col
                return True
        return False
    no_common_exists=all(augment(col,set()) for col in eligible)
    if no_common_exists:
        blocked=[set() for _ in board]
        for slot,col in match.items():
            blocked[slots[slot]].add(col)
        completed=[]
        for i,row in enumerate(board):
            retain=set(sorted(choices[i]-blocked[i])[:need[i]])
            completed.append(tuple(int(v==1 or (v==2 and j in retain)) for j,v in enumerate(row)))
        assert all(lo<=sum(row)<=hi for row,(lo,hi) in zip(completed,quotas))
        assert not any(all(v for v in col) for col in zip(*completed))
        assert all(x==2 or x==y for r,s in zip(board,completed) for x,y in zip(r,s))
    return local_exists,local_always,common_exists,not no_common_exists


def brute(board,quotas):
    domains=[]
    for row,(lo,hi) in zip(board,quotas):
        poss=[t for t in product((0,1),repeat=len(row))
              if lo<=sum(t)<=hi and all(x==2 or x==y for x,y in zip(row,t))]
        if not poss:return None
        domains.append(poss)
    truth=set()
    for c in product(*domains):
        truth.add((all(any(r) for r in c),any(all(col) for col in zip(*c))))
    return tuple(v for i in (0,1) for v in (any(x[i] for x in truth),all(x[i] for x in truth)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rng=Random(692);C=Counter()
    def probe(board,limits):
        q=fast(board,limits);assert q==brute(board,limits);C['matched']+=1
        if q is None:
            C['no_feasible_completion']+=1;return
        any_local,all_local,any_common,all_common=q
        assert not any_common or any_local
        assert not all_common or all_local
        C['local_possible_common_impossible']+=any_local and not any_common
        C['local_guaranteed_common_not_guaranteed']+=all_local and not all_common
        C['common_possible_not_guaranteed']+=any_common and not all_common
        C['common_guaranteed']+=all_common
    q2=[(i,j) for i in range(3) for j in range(i,3)]
    for vals in product(range(3),repeat=4):
        for quota in product(q2,repeat=2):
            probe((vals[:2],vals[2:]),quota)
    for _ in range(1200):
        R=rng.randint(1,3);K=rng.randint(1,5)
        board=[tuple(rng.choices(range(3),weights=(2,2,5),k=K)) for _ in range(R)]
        lim=[tuple(sorted((rng.randint(0,K),rng.randint(0,K)))) for _ in range(R)]
        probe(board,lim)
    atomic(a.out,dict(route='partial_relation_scope_certificates',counts=C,
                      scope='Typed nonempty rows/columns, fixed yes/no/optional cells, independent legal row cardinality bands. Exhaustive 2-by-2 partial worlds and independent direct completion enumeration on seeded larger cases. No text decoder and no benchmark preference used to decide truth.'))
if __name__=='__main__':
    main()
