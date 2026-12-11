"""Check text/canonical feasible-set differences under the complete typed mode policy."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from collections import Counter,defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_multimode_fixed_milestones_v529 import ARC,STRUCT,canon,grammar,extract,match
from research_rcpsp_dropped_edges_v518 import topology,reaches

def mode_choose(C,V):
    ds={(0,0):(0,())}
    for j,modes in sorted(V.items()):
        new={}
        for m,t,q in modes:
            if any(v>c for v,c in zip(q[:2],C[:2])):continue
            for (u,v),(total,trail) in ds.items():
                r,s=u+q[2],v+q[3]
                if r>C[2] or s>C[3]:continue
                if (r,s) not in new or total+t<new[r,s][0]:
                    new[r,s]=(total+t,trail+((j,m,t,q),))
        ds=new
    if not ds:return None
    return {j:(m,t,q) for j,m,t,q in min(ds.values())[1]}

def serial(V,E,M):
    u,v=min(V),max(V);A={(u,i) for i in V if i!=u}|{(i,v) for i in V if i!=v}
    ord0=topology(V,E|A);assert ord0
    r={};t=0
    for j in ord0:r[j]=t;t+=M[j][1]
    return r

def feasible(C,V,E,M,T,period_for_nonrenew=False):
    if set(M)!=set(V) or set(T)!=set(V) or any(M[k] not in V[k] for k in V):return False
    if T[min(V)]!=0 or T[max(V)]!=max(T[j]+M[j][1] for j in V):return False
    if any(T[u]+M[u][1]>T[v] for u,v in E):return False
    slots=[Counter() for i in C[:4 if period_for_nonrenew else 2]]
    for j,(m,t,q) in M.items():
        if type(T[j])!=int or T[j]<0:return False
        for i,ss in enumerate(slots):
            ss[T[j]]+=q[i];ss[T[j]+t]-=q[i]
    for c,x in zip(C,slots):
        k=0
        for s,g in sorted(x.items()):
            k+=g
            if not 0<=k<=c:return False
    if period_for_nonrenew:return True
    return all(sum(q[i] for m,t,q in M.values())<=C[i] for i in (2,3))
def mode_budget_false_friend(C,V,E):
    val=[]
    for k in (2,3):
        opts={i:[m for m in ms if all(v<=c for v,c in zip(m[2],C))] for i,ms in V.items()}
        if not all(opts.values()):continue
        M={i:max(ms,key=lambda w:w[2][k]) for i,ms in opts.items()}
        if sum(q[k] for m,d,q in M.values())<=C[k]:continue
        T=serial(V,E,M)
        assert feasible(C,V,E,M,T,True) and not feasible(C,V,E,M,T)
        val.append((k,sum(q[k] for m,d,q in M.values()),C[k]))
    return val

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--size',type=int,choices=(10,20,30),required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    C0=json.loads(a.audit.read_text())['aligned']; G=grammar(json.loads(content(a.root/'rcpsp-mm-structs.json',STRUCT)))
    R={x['source_instance']:x for x in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if x['source_family']=='RCPSP-MM' and x['source_instance'].startswith(f'j{a.size}')}
    file=a.root/f'j{a.size}.mm.zip';content(file,ARC[a.size]);cnt=Counter();data={};example={}
    with ZipFile(file) as z:
        ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
        for k,r in C0.items():
            raw=z.read(ns[k]);C,V,E=canon(raw,a.size)
            d,why=extract(R[k]['problem_text'],G,a.size);assert d and not why
            m,et=match((C,V,E),d);assert m and len(E-et)==r['omitted']
            M=mode_choose(C,V)
            if not M:cnt['no_valid_mode_assignment']+=1;continue
            assert feasible(C,V,E,M,serial(V,E,M))
            cnt['feasible_mode_roots']+=1; rr=reaches(V,et)
            count=0; witness=None
            for u,v in E-et:
                if v in rr[u] or u==min(V) or v==max(V):continue
                T=serial(V,et|{(v,u)},M)
                assert feasible(C,V,et,M,T) and not feasible(C,V,E,M,T)
                witness=(u,v,T[u],T[v],M[u][1]);count+=1
            if count:
                cnt['feasible_set_difference_cases']+=1;cnt['material_edges_verified']+=count
                if len(example)<3:example[k]=witness
            wrong=mode_budget_false_friend(C,V,E)
            if wrong:cnt['period_only_nonrenewable_would_be_wrong']+=1
            data[k]=dict(material_edges_verified=count,budget_scope_conflicts=wrong)
    atomic(a.out,dict(route='multimode_schedule_witnesses_both_resources',size=a.size,counts=cnt,cases=data,examples=example,
      notes='Exact DP finds a global mode assignment meeting nonrenewable totals and per-task renewable caps. A serial topological witness respecting rendered edges violates a particular missing original edge. Separate counterfactual uses the wrong per-period budget reading; this does not mean that the author explicitly encoded that reading.'))
if __name__=='__main__':main()
