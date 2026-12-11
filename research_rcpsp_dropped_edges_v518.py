"""Audit material missing precedences with exact feasible-schedule counterexamples."""
import argparse,json,re,heapq
from pathlib import Path
from zipfile import ZipFile
from collections import Counter,defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_render_audit_v517 import PSP,STRUCTS,canonical,grammar,render,align,norm

def topology(V,E):
    out=defaultdict(list);inc={k:0 for k in V}
    for a,b in E:out[a].append(b);inc[b]+=1
    h=[k for k,n in inc.items() if not n];heapq.heapify(h);seq=[]
    while h:
        u=heapq.heappop(h);seq.append(u)
        for v in out[u]:
            inc[v]-=1
            if not inc[v]:heapq.heappush(h,v)
    return seq if len(seq)==len(V) else None

def reaches(V,E):
    out=defaultdict(list)
    for a,b in E:out[a].append(b)
    T=topology(V,E);assert T is not None
    flow={u:set() for u in V}
    for u in reversed(T):
        for v in out[u]:flow[u].add(v);flow[u].update(flow[v])
    return flow
def serial(c,V,E):
    t=topology(V,E);assert t is not None
    ans={};s=0
    for j in t:
        d,r=V[j];assert all(q<=v for q,v in zip(r,c,strict=True))
        ans[j]=s;s+=d
    # Milestone policies are enforced separately, never counted as a hidden violation.
    assert ans[min(V)]==0 and ans[max(V)]==s
    return ans
def verified(C,V,E,T):
    if any(T[u]+V[u][0]>T[v] for u,v in E):return False
    event=[Counter() for x in C]
    for j,(d,q) in V.items():
        s=T[j]
        if type(s)!=int or s<0:return False
        for k,n in enumerate(q):
            event[k][s]+=n;event[k][s+d]-=n
    for c,e in zip(C,event):
        value=0
        for t in sorted(e):
            value+=e[t]
            if value<0 or value>c:return False
        if value:return False
    return T[min(V)]==0 and T[max(V)]==max(T[u]+V[u][0] for u in V)
def can_succ(raw):
    a=raw.decode().split('PRECEDENCE RELATIONS:')[1].split('REQUESTS/DURATIONS:')[0]
    return {i:[*js] for i,m,n,*js in (list(map(int,l.split())) for l in a.splitlines() if re.fullmatch(r'\s*\d+(?:\s+\d+)+\s*',l))}
def named(s,n):
    return re.search(r'(?<!\w)'+re.escape(n)+r'(?!\w)',s,re.I) is not None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--structs',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    g=grammar(json.loads(content(a.structs,STRUCTS)));content(a.zip,PSP)
    old=json.loads(a.audit.read_text())['case_summary']
    data={r['source_instance']:r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='RCPSP-SM'}
    cases={};cts=Counter(); witnesses=[]
    with ZipFile(a.zip) as z:
        names={n.rsplit('/',1)[-1]:n for n in z.namelist()}
        for k,r in old.items():
            if r['unexpected_edges'] or not r['missing_edges']:continue
            raw=z.read(names[k]);C,V,E=canonical(raw);succ=can_succ(raw)
            Prose=data[k]['problem_text'];body,why=render(Prose,g);assert body and not why
            aligned,why=align((C,V,E),body);assert not why
            ok,foreign,missing,order,mp,et=aligned; assert not foreign and missing==r['missing_edges']
            rev={v:k0 for k0,v in mp.items()};rr=reaches(V,et)
            missing0=sorted(E-et);material=[];signature=[];human_lines=[norm(x) for x in Prose.splitlines()]
            for u,v in missing0:
                cts['missing']+=1
                w=succ[u]
                line=rev[u]+' must finish before '+rev[w[0]]+' can start.' if w else ''
                # Exact sentence from the shipped single-successor surface template;
                # additionally ensure no other line mentions both names, to fight parser artifacts.
                if len(w)>1 and v in w[1:] and line in human_lines and not any(named(s,rev[u]) and named(s,rev[v]) for s in human_lines):
                    signature.append((u,v));cts['matching_truncation_signature']+=1
                if v in rr[u] or u==min(V) or v==max(V):cts['redundant_or_milestone']+=1;continue
                assert v not in rr[u] and u not in rr[v] # text graph is canonical subset
                if V[v][0]<=0:continue
                src,end=min(V),max(V)
                anchor={(src,i) for i in V if i!=src}|{(i,end) for i in V if i!=end}
                forced={(v,u)}
                T=serial(C,V,et|anchor|forced)
                assert verified(C,V,et,T) and not verified(C,V,E,T) and T[v]<T[u]+V[u][0]
                material.append((u,v));cts['material_edges_with_witness']+=1
                if len(witnesses)<3:witnesses.append(dict(case=k,canonical_edge=[u,v],starts_of_two_jobs=[T[u],T[v]],duration_predecessor=V[u][0],verified_prose_graph=True,violates_original=True))
            cases[k]=dict(missing=len(missing0),signature=len(signature),material=len(material))
    atomic(a.out,dict(route='rcpsp_missing_constraint_exhaustive_witness',affected_cases=len(cases),cases_with_material=sum(v['material']>0 for v in cases.values()),
       aggregate=cts,caseload=cases,witness_examples=witnesses,
       notes='A material missing edge has no substitute path, is not implied by start/end milestones, and admits a verified capacity-safe schedule that violates the original edge. This does not show that the reported optimum necessarily changes. Do not use benchmark as a clean label source without per-root audit.'))
if __name__=='__main__':main()
