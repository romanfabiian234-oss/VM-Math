"""Search for checked feasible prose schedules below proven canonical optima."""
import argparse,json,math,re
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
from zipfile import ZipFile
from time import monotonic
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_render_audit_v517 import PSP,STRUCTS,canonical,grammar,render,align
from research_rcpsp_dropped_edges_v518 import topology,verified

OPT='9036456d909d5d2102975c13dd6fe36fe503b3ed1df5b91fa652aa7dc9648ee3'
def lower(C,V,E):
    tail={j:V[j][0] for j in V}
    ad=defaultdict(list)
    for u,v in E:ad[u].append(v)
    for u in reversed(topology(V,E)):
        tail[u]=V[u][0]+max([tail[v] for v in ad[u]]+[0])
    res=max((math.ceil(sum(d*q[k] for d,q in V.values())/v) for k,v in enumerate(C)),default=0)
    return max(max(tail.values()),res),tail

def earliest(C,V,E,tail,priority):
    preds=defaultdict(list);kids=defaultdict(list)
    for a,b in E:preds[b].append(a);kids[a].append(b)
    remaining={u:len(preds[u]) for u in V};q={i for i in V if not remaining[i]};t0={}
    H=sum(d for d,w in V.values())+1
    caps=[[c]*H for c in C]
    for _ in V:
        j=min(q,key=lambda i:(priority[i],i));q.remove(j);d,w=V[j]
        s=max([t0[u]+V[u][0] for u in preds[j]]+[0]); rs=[(Ck,v) for Ck,v in zip(caps,w) if v]
        while True:
            fail=-1
            for u in range(s,s+d):
                if any(cc[u]<v for cc,v in rs):
                    fail=u;break
            if fail<0:break
            s=fail+1
        t0[j]=s
        for cc,v in rs:
            for u in range(s,s+d):cc[u]-=v
        for u in kids[j]:
            remaining[u]-=1
            if not remaining[u]:q.add(u)
    return t0

def walk(C,V,E,r,tries):
    lb,t=lower(C,V,E)
    found=None;seq=None
    for i in range(tries):
        z={k:-t[k]*(1. if i==0 else r.uniform(.45,1.55)) for k in V}
        T=earliest(C,V,E,t,z);v=T[max(V)]
        assert v>=lb
        if found is None or v<found:
            assert verified(C,V,E,T)
            found=v;seq=T
            if v==lb:break
    return found,seq,lb

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--structs',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--opt',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    start=monotonic();g=grammar(json.loads(content(a.structs,STRUCTS)));content(a.zip,PSP)
    O={}
    for l in content(a.opt,OPT).decode().splitlines():
        if re.fullmatch(r'\s*\d+\s+\d+\s+\d+\s+\d+\.\d+\s*',l):
            p,q,v,t=l.split();O[f'j30{int(p)}_{int(q)}.sm']=int(v)
    assert len(O)==480
    old=json.loads(a.audit.read_text())['caseload']
    data={r['source_instance']:r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='RCPSP-SM'}
    cases={};proofs={};cnt=Counter()
    with ZipFile(a.zip) as z:
        ns={x.rsplit('/',1)[-1]:x for x in z.namelist()}
        for i,(k,v) in enumerate(sorted(old.items())):
            if not v['material']:continue
            can=canonical(z.read(ns[k]));C,V,E=can
            prose,why=render(data[k]['problem_text'],g);assert prose and not why
            q,why=align(can,prose);assert not why
            ok,foreign,missing,order,mp,e=q;assert not foreign
            s,f=min(V),max(V)
            anchors={(s,i) for i in V if i!=s}|{(i,f) for i in V if i!=f}
            e=e|anchors;ca=E|anchors
            seed=a.seed*1000+i
            prose_z, schedule, low=walk(C,V,e,Random(seed),160)
            can_z, csc, can_lb=walk(C,V,ca,Random(seed),160)
            opt=O[k];assert can_z>=opt and can_lb<=opt
            valid_original=verified(C,V,ca,schedule)
            if prose_z<opt:
                assert not valid_original and verified(C,V,e,schedule)
                proofs[k]={str(i):t for i,t in schedule.items()};cnt['objective_change_proven']+=1
            cnt['prose_greedy_strictly_better_than_canonical_greedy']+=prose_z<can_z
            cnt['benchmark_bks_matches_official']+=data[k]['bks']==opt
            cases[k]=dict(prose_feasible_upper=prose_z,prose_lower=low,canonical_feasible_upper=can_z,canonical_proven_opt=opt,
                witness_valid_for_original=valid_original,official_objective_changed=prose_z<opt)
    proof=a.out.with_suffix('.witnesses.json');atomic(proof,proofs)
    atomic(a.out,dict(route='rcpsp_prose_makespan_gap_witnesses',seed=a.seed,n=len(cases),counts=dict(cnt),cases=cases,
      objective_change_examples={k:v for k,v in cases.items() if v['official_objective_changed']},wall_s=monotonic()-start,
      notes='Any verified schedule below independently published original optimum proves the rendered problem objective differs; cases without such a witness are unresolved. Do not claim that found prose upper bounds are optimal. Fixed paired greedy priority trials and public target values used only after search.'))
if __name__=='__main__':main()
