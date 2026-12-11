"""Counterfactual single-rule Horn deletions via bitset worklist saturation."""
import argparse
from collections import deque
from pathlib import Path
import random
import statistics
from time import process_time_ns
from experiment_queue import atomic


def index(n,clauses):
    edges=[[] for _ in range(n)]
    for i,(pre,head) in enumerate(clauses):
        for p in pre:
            edges[p].append(i)
    return edges


def boolean(clauses,edges,drop=-1):
    need=[len(pre) for pre,_ in clauses]
    known=set(); queue=deque()
    def add(x):
        if x not in known:
            known.add(x);queue.append(x)
    for i,(pre,head) in enumerate(clauses):
        if i!=drop and not pre:
            add(head)
    while queue:
        w=queue.popleft()
        for i in edges[w]:
            if i!=drop:
                need[i]-=1
                if need[i]==0:
                    add(clauses[i][1])
    return known


def bit_closure(n,clauses,edges):
    # Index M is the original unmodified context.
    m=len(clauses);all_cases=(1<<(m+1))-1
    live_rule=[all_cases^(1<<i) for i in range(m)]
    have=[0]*n
    queue=deque(range(m));in_queue=[True]*m
    while queue:
        i=queue.popleft();in_queue[i]=False
        pre,h=clauses[i]; v=live_rule[i]
        for x in pre:
            v&=have[x]
            if not v:
                break
        if v&~have[h]:
            have[h]|=v
            for t in edges[h]:
                if not in_queue[t]:
                    queue.append(t);in_queue[t]=True
    return have


def baseline(n,clauses,edges):
    out=[0]*n
    for i in range(len(clauses)+1):
        for h in boolean(clauses,edges,i):
            out[h]|=1<<i
    return out


def truth(n,clauses,drop):
    compatible=[]
    for vv in range(1<<n):
        if all(i==drop or (not all(vv&(1<<a) for a in pre)) or vv&(1<<b)
               for i,(pre,b) in enumerate(clauses)):
            compatible.append(vv)
    shared=(1<<n)-1
    for v in compatible:
        shared&=v
    return {j for j in range(n) if shared&(1<<j)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(681)
    count=0; identities=0; changed=0
    for t in range(220):
        n=rng.randint(2,24);m=rng.randint(1,45)
        if t<35:
            n=min(n,8)
            m=min(m,17)
        cl=[(tuple(sorted(rng.sample(range(n),rng.randrange(min(4,n)+1)))),rng.randrange(n)) for _ in range(m)]
        if t%7==0:
            cl.append(cl[0])
        ed=index(n,cl);fast=bit_closure(n,cl,ed);old=baseline(n,cl,ed)
        assert fast==old
        count+=n*(len(cl)+1)
        for i in range(len(cl)+1):
            if t<35:
                assert truth(n,cl,i)==boolean(cl,ed,i);identities+=1
            if i<len(cl):
                changed+=any(bool(b&(1<<i))!=bool(b&(1<<len(cl))) for b in fast)
    n=680
    wide=[((),0),((),1)]
    for i in range(2,n):
        wide.append(((i-1,),i))
        if i%5!=0:
            wide.append(((i-2,),i))
        if i>8 and i%4==0:
            wide.append(((i,),i-4))
        if i>6 and i%7==0:
            wide.append(((i-5,i-6),i))
    rng.shuffle(wide);e=index(n,wide)
    p0=[];p1=[]
    for i in range(3):
        st=process_time_ns();old=baseline(n,wide,e);p0.append(process_time_ns()-st)
        st=process_time_ns();fast=bit_closure(n,wide,e);p1.append(process_time_ns()-st)
        assert old==fast
    atomic(a.out,dict(route='horn_single_deletion_bitset_exact',generated_graphs=220,exact_graph_atom_case_matches=count,
        independent_all_models_matches=identities,changed_counterfactual_contexts=changed,
        wide_rules=len(wide),wide_atoms=n,wide_repeated_agenda_ns=statistics.median(p0),wide_bitset_ns=statistics.median(p1)))
if __name__=='__main__':main()
