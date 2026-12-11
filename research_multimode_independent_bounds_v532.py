"""Budget-constrained path/energy lower bounds for multimode precedences."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from random import Random
from collections import defaultdict,Counter
from math import ceil
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_multimode_fixed_milestones_v529 import STRUCT,ARC,canon,grammar,extract,match
from research_rcpsp_dropped_edges_v518 import topology
from research_multimode_counterwitness_v530 import feasible
from research_multimode_optimum_gap_v531 import best

def path(V,E,w):
    inc=defaultdict(list)
    for a,b in E:inc[b].append(a)
    val={}
    for i in topology(V,E):
        j,z=max([val[k] for k in inc[i]]+[(0,())])
        val[i]=(j+w[i],z+(i,))
    return max(val.values())
def budget_min(C,V,cost):
    state={(0,0):0}
    for j,ms in sorted(V.items()):
        next0={}
        for m,t,v in ms:
            if any(q>c for q,c in zip(v[:2],C[:2])):continue
            c=cost(j,t,v)
            for (u,z),para in state.items():
                a,b=u+v[2],z+v[3]
                if a>C[2] or b>C[3]:continue
                k=(a,b); P=c+para
                if k not in next0 or P<next0[k]:next0[k]=P
        state=next0
    assert state;return min(state.values())
def bounds(C,V,E,seed):
    rng=Random(seed)
    P=[]
    options=[{r:min(t for m,t,q in M) for r,M in V.items()},
             {r:max(t for m,t,q in M) for r,M in V.items()}]
    for _ in range(4):
        options.append({r:rng.choice(M)[1] for r,M in V.items()})
    for w in options:
        pp=path(V,E,w)[1]
        if pp not in P:P.append(pp)
    vals=[]
    for q in P:
        S=set(q);vals.append(budget_min(C,V,lambda j,t,r:t if j in S else 0))
    energy=[ceil(budget_min(C,V,lambda j,t,v:t*v[k])/C[k]) for k in range(2)]
    return max(vals+energy),dict(path_count=len(vals),paths=vals,renewable_energy=energy)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    a0=json.loads(a.audit.read_text())['aligned'];G=grammar(json.loads(content(a.root/'rcpsp-mm-structs.json',STRUCT)))
    R={x['source_instance']:x for x in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if x['source_family']=='RCPSP-MM' and x['source_instance'].startswith('j30')}
    f=a.root/'j30.mm.zip';content(f,ARC[30]);possible=[]
    with ZipFile(f) as z:
        ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
        for k,r in a0.items():
            if not r['material']:continue
            C,V,E=canon(z.read(ns[k]),30);t,why=extract(R[k]['problem_text'],G,30);assert t and not why
            mp,et=match((C,V,E),t);assert mp
            s,f=min(V),max(V);anc={(s,i) for i in V if i!=s}|{(i,f) for i in V if i!=f}
            E=E|anc;et=et|anc
            low={j:min(d for m,d,q in opts) for j,opts in V.items()}
            dif=path(V,E,low)[0]-path(V,et,low)[0]
            possible.append((dif,k,C,V,E,et))
    outcomes={};proofs={}
    for n,(difference,k,C,V,E,et) in enumerate(sorted(possible,key=lambda t:(-t[0],t[1]))[:18]):
        w,p= bounds(C,V,E,53201+n)
        u,M,T=best(C,V,et,53201+n)
        assert feasible(C,V,et,M,T)
        hit=u<w
        if hit:
            assert not feasible(C,V,E,M,T)
            proofs[k]={'modes':{j:m for j,(m,d,x) in M.items()},'starts':T}
        outcomes[k]=dict(original_lower=w,rendered_feasible_upper=u,strict_proof=hit,lower_bound_components=p,
           prescreen_path_difference=difference)
    output=a.out.with_suffix('.private-witnesses.json');atomic(output,proofs)
    atomic(a.out,dict(route='multimode_no_reference_bound_separation',candidate_roots=len(possible),searched=len(outcomes),
      independently_proved=len(proofs),cases=outcomes,
      notes='Choose 18 candidates before the constructive search using canonical-vs-rendered longest-path difference, which uses no benchmark answer. Exact DP minimizes duration along each explicit original path over all global nonrenewable budgets; independently minimizes cumulative energy per renewable resource. A checked rendered feasible upper below these bounds proves objective difference. Does not claim rendered optimum.'))
if __name__=='__main__':main()
