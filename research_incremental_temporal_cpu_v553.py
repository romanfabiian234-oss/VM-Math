"""Matched CPU benchmark after correctness checks, no background load balancing trick."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_strict_temporal_inference_v551 import strict_closure
from research_incremental_temporal_closure_v552 import insert

def sample(n,kind,g):
    if kind=='layered':
        W=[(i//4)*7+g.randrange(7) for i in range(n)]
        edges=[(u,v,W[v]-W[u]-g.randint(1,8),bool(g.getrandbits(1))) for u in range(n) for v in range(u+1,n) if 0<v//4-u//4<=2 and g.random()<.21]
    else:
        W=[g.randint(0,55) for _ in range(n)]
        edges=[(u,v,W[v]-W[u]-g.randint(1,8),bool(g.getrandbits(1))) for u in range(n) for v in range(n) if u!=v and ((u+1)%n==v or g.random()<.045)]
    add=[]
    for j in range(15):
        u,v=g.sample(range(n),2)
        off=g.choice((-3,-2,-1,0,1,2,4,8))
        add.append((u,v,W[v]-W[u]+off,j%2==0))
    return edges,add
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rr=Random(553);out={}
    for n in (16,32,64,96):
        for kind in ('layered','interlinked'):
            res={'fresh_all_pairs':[],'incremental_insert':[]};Q=Counter();per_kind={}
            for g in range(5):
                E,seq=sample(n,kind,rr);A=strict_closure(n,E);assert A is not None
                for i,x in enumerate(seq):
                    order=('fresh_all_pairs','incremental_insert') if (i+g)%2==0 else ('incremental_insert','fresh_all_pairs')
                    v={}
                    for k in order:
                        start=process_time_ns()
                        v[k]=strict_closure(n,[*E,x]) if k=='fresh_all_pairs' else insert(A,x)
                        ms=(process_time_ns()-start)/1e6
                        res[k].append(ms)
                        cond='rejected' if v[k] is None else 'neutral' if v[k]==A else 'changed'
                        per_kind.setdefault(cond,{}).setdefault(k,[]).append(ms)
                    assert v['fresh_all_pairs']==v['incremental_insert']
                    W=v['incremental_insert'];Q['tested']+=1;Q['rolled_back_infeasible']+=W is None
                    if W is not None:
                        Q['changed']+=W!=A;E.append(x);A=W
            out[f'{n}/{kind}']=dict(checks=Q,whole_median_cpu_ms={k:round(median(v),5) for k,v in res.items()},
                 by_result_type_median_cpu_ms={f:{k:round(median(v),5) for k,v in q.items()} for f,q in per_kind.items()})
    atomic(a.out,dict(route='matched_exact_temporal_cpu',cohorts=out,
     notes='Five distinct generated roots per cohort, fifteen candidate insertions sampled before timing, alternating paired execution order, CPU time of each method only. Validate exact closure matrices including strict flags, not only answer. No GPU and no production-throughput extrapolation. Initialization and lexical extraction excluded equally.'))
if __name__=='__main__':main()
