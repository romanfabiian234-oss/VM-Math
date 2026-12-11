"""Quantify malformed multimode objectives against official proven optima."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from random import Random
from collections import Counter
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_multimode_fixed_milestones_v529 import ARC,STRUCT,canon,grammar,extract,match
from research_multimode_counterwitness_v530 import feasible
from research_rcpsp_objective_witness_v519 import lower,earliest

OPT={10:'8502130a5e0e7268bc795dd42cccc004b95bc9f52c00bfbac4ef11fb2b8f90d7',
20:'e248727b7a6eae3af3dd1155275705ee010f5cfa160eea22ac55932461fcb6c2'}

def choose(C,V,w):
    D={(0,0):(0,())}
    for j,opts in sorted(V.items()):
        new={}
        for m,t,q in opts:
            if any(a>b for a,b in zip(q[:2],C[:2])):continue
            for (u,v),(cost,trail) in D.items():
                s,r=u+q[2],v+q[3]
                if s>C[2] or r>C[3]:continue
                nc=cost+t*w[j]
                if (s,r) not in new or nc<new[s,r][0]:new[s,r]=(nc,trail+((j,m,t,q),))
        D=new
    if not D:return None
    return {j:(m,t,q) for j,m,t,q in min(D.values())[1]}

def best(C,V,E,seed):
    R=Random(seed);v0=None;mv=None;sv=None
    opts=[]
    for k in range(9):
        w={j:1 if k<=0 else R.randrange(1,6) for j in V}
        ms=choose(C,V,w);assert ms
        key=tuple(m for i,(m,t,r) in sorted(ms.items()))
        if key in opts:continue
        opts.append(key)
        D={j:(t,r[:2]) for j,(m,t,r) in ms.items()}
        lb,tt=lower(C[:2],D,E)
        for a in range(42):
            rank={u:-tt[u]*(1 if a==0 else R.uniform(.35,1.65)) for u in V}
            ss=earliest(C[:2],D,E,tt,rank);v=ss[max(V)]
            if v0 is None or v<v0:
                assert feasible(C,V,E,ms,ss)
                v0,mv,sv=v,ms,ss
                if v==lb:break
    return v0,mv,sv

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--size',type=int,choices=(10,20),required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    C0=json.loads(a.audit.read_text())['aligned'];G=grammar(json.loads(content(a.root/'rcpsp-mm-structs.json',STRUCT)))
    R={x['source_instance']:x for x in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if x['source_family']=='RCPSP-MM' and x['source_instance'].startswith(f'j{a.size}')}
    file=a.root/f'j{a.size}.mm.zip';content(file,ARC[a.size])
    O={}
    for l in content(a.root/f'j{a.size}.mm.opt',OPT[a.size]).decode().splitlines():
        if re.fullmatch(r'\s*\d+\s+\d+\s+\d+\s+\d+\.\d+\s*',l):
            n,k,h,t=l.split();O[f'j{a.size}{int(n)}_{int(k)}.mm']=int(h)
    assert len(O)==640
    ct=Counter();d={};prove={}
    with ZipFile(file) as z:
        ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
        for i,(k,r) in enumerate(C0.items()):
            if not r['material']:continue
            C,V,E=canon(z.read(ns[k]),a.size);old=O[k];assert old<16384
            b,why=extract(R[k]['problem_text'],G,a.size);assert b and not why
            m,et=match((C,V,E),b);assert m
            src,snk=min(V),max(V)
            A={(src,j) for j in V if j!=src}|{(j,snk) for j in V if j!=snk}
            Z,md,st=best(C,V,et|A,531000+a.size*100+i)
            control,cm,ch=best(C,V,E|A,531000+a.size*100+i)
            assert control>=old
            q=dict(original_proven_opt=old,rendered_feasible_upper=Z,canonical_control_upper=control,published_bks=R[k]['bks'])
            ct['material_cases_checked']+=1
            ct['rendered_strictly_below_original_opt']+=Z<old
            ct['orig_opt_eq_bks']+=old==R[k]['bks']
            valid=feasible(C,V,E,md,st)
            if Z<old:
                assert not valid
                d[k]=q;prove[k]={'mode':{j:m for j,(m,t,w) in md.items()},'start':st}
    atomic(a.out.with_suffix('.private-witnesses.json'),prove)
    atomic(a.out,dict(route='multimode_rendered_objective_disagreement',size=a.size,counts=ct,proved=d,
      notes='Official proven optimum for original graph, and validated rendered feasible schedules only. Serialized witness modes obey both original resource types; only precedence graph differs. Same finite constructive budget for canonical negative controls. No claim of optimal rendered schedule.'))
if __name__=='__main__':main()
