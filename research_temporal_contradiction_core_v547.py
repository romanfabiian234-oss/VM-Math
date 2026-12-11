"""Explain provable contradictions without guessing which clause is wrong."""
import argparse
from pathlib import Path
from random import Random
from collections import Counter
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import D0,R0,L0,U0,reduced,closure,fweight,validate

def tagged(d,R,L,U,H):
    n=len(d)
    e={f'relation:{i}':fweight(d,r) for i,r in enumerate(R)}
    for i,t in enumerate(d):
        e[f'release:{i}']=(n,i,L.get(i,0))
        e[f'finish-window:{i}']=(i,n,t-min(U.get(i,H),H))
    return e

def cycle_receipt(n,edges):
    curr=[0]*n;trace=[None]*n;node=None
    for _ in range(n):
        node=None
        for name,(a,b,z) in edges.items():
            if curr[b]<curr[a]+z:curr[b]=curr[a]+z;trace[b]=name;node=b
        if node is None:return None
    seen={};cycle=[]
    while node not in seen:
        seen[node]=len(cycle)
        k=trace[node];assert k is not None
        a,b,w=edges[k];assert b==node
        cycle.append(k);node=a
    found=list(reversed(cycle[seen[node]:]))
    return found

def verify(edges,proof):
    if not proof or len(set(proof))!=len(proof) or any(k not in edges for k in proof):return False
    E=[edges[k] for k in proof]
    return all(E[i][1]==E[(i+1)%len(E)][0] for i in range(len(E))) and sum(w for a,b,w in E)>0

def projection(n,E):
    return closure(n,E.values())

def core(n,E):
    c=cycle_receipt(n,E)
    if c is None:
        assert projection(n,E) is not None
        return None
    assert projection(n,E) is None and verify(E,c)
    # Retain only the simple source cycle. Each edge is necessary within THIS proof,
    # but can be dispensable in the full inconsistent input.
    small={k:E[k] for k in c}
    for key in small:
        assert projection(n,{k:v for k,v in small.items() if k!=key}) is not None
    bad=0
    assert not verify(E,c[:-1]);bad+=1
    assert not verify(E,c+[c[-1]]);bad+=1
    # Set all same edge positions with a nonpositive total weight.
    adj=E.copy();k=c[0];a,b,v=adj[k];margin=sum(E[z][2] for z in c);adj[k]=(a,b,v-margin)
    assert not verify(adj,c);bad+=1
    return c,margin,bad

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    hyp={'typed_at_16':(R0,16),
         'typed_at_15':(R0,15),
         'all_relationships_misread_as_FS_at_16':(tuple((u,v,'FS',k) for u,v,_,k in R0),16)}
    results={}
    for name,(R,H) in hyp.items():
        E=tagged(D0,R,L0,U0,H);c=core(len(D0)+1,E)
        results[name]=dict(feasible=c is None)
        if c:
            P,mar,_=c;results[name].update(cycle=P,positive_margin=mar)
    assert results['typed_at_16']['feasible'] and not results['typed_at_15']['feasible']
    out=Counter();g=Random(547)
    for i in range(750):
        n=g.randint(2,9);d=[g.randint(1,15) for j in range(n)]
        R=[(u,v,g.choice(('FF','SS','SF','FS')),g.randint(-6,10)) for u in range(n) for v in range(n) if u!=v and g.random()<.22]
        E=tagged(d,R,{}, {},g.randint(9,45))
        record=core(n+1,E)
        out['controls']+=1;out['inconsistent']+=bool(record)
        if record:
            keys,mar,bad=record
            out['minimal_proof_edges_checked']+=len(keys)
            out['invalid_receipts_rejected']+=bad
            out['contains_only_relative_relations']+=all(k.startswith('relation:') for k in keys)
    atomic(a.out,dict(route='positive_circuit_contradiction_core',cmu=results,controls=out,
     scope='Proof establishes co-inconsistency of named bounds and edge-minimality of that cycle only. It does not identify a bad clause or assert uniqueness. Fixed task durations and authoritative typed table.'))
if __name__=='__main__':main()
