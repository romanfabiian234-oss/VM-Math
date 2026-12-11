"""Extend the canonical-vs-rendered RCPSP graph check to j30/j60/j90/j120."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
from itertools import permutations
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import PSP,STRUCTS,canonical,grammar,render,align
from research_rcpsp_dropped_edges_v518 import reaches

ARCH={30:PSP,60:'bdb4e04c7ea3991d95180dda9d8cb2d5498a5770f5b546515d65c9a932594eab',
      90:'9aa629891a2bb25db8f860a722e1b710c2005dbe5871aa7e0add8abdaeb6e9ce',
      120:'52a42df7146a0a409ede597be8b864d8748a4578a3d94bd477469172a5477b3b'}

def subset_match(c,t):
    C,V,E=c;caps,node,e,n=t
    pg=defaultdict(list);tg=defaultdict(list);incoming=defaultdict(list);outgoing=defaultdict(list)
    for u,v in E:pg[u].append(v);tg[v].append(u)
    for u,v in e:outgoing[u].append(v);incoming[v].append(u)
    loops=0
    for P in permutations(range(len(C))):
        if tuple(caps[i] for i in P)!=C:continue
        candidate={j:(d,tuple(w[i] for i in P)) for j,(d,w) in node.items()}
        if Counter(candidate.values())!=Counter(V.values()):continue
        option={j:{k for k,v in V.items() if v==val and len(incoming[j])<=len(tg[k]) and len(outgoing[j])<=len(pg[k])}
            for j,val in candidate.items()}
        def rec(map0,domain):
            nonlocal loops
            loops+=1
            if loops>50000:return None
            if not domain:return map0
            # Propagate support of required edges and uniqueness of each assigned name.
            z={k:set(v) for k,v in domain.items()}
            progress=True
            while progress:
                progress=False
                for u in z:
                    opts=set()
                    for h in z[u]:
                        if all((v in map0 and (h,map0[v]) in E) or (v in z and bool(z[v]&set(pg[h]))) for v in outgoing[u]) and all(
                            (v in map0 and (map0[v],h) in E) or (v in z and bool(z[v]&set(tg[h]))) for v in incoming[u]):opts.add(h)
                    if not opts:return None
                    if opts!=z[u]:z[u]=opts;progress=True
            u=min(z,key=lambda k:(len(z[k]),-len(incoming[k])-len(outgoing[k]),k))
            for h in sorted(z[u]):
                rem={k:v-{h} for k,v in z.items() if k!=u}
                if any(not v for v in rem.values()):continue
                out=rec(map0|{u:h},rem)
                if out is not None:return out
            return None
        m=rec({},option)
        if m is not None:
            transformed={(m[u],m[v]) for u,v in e};assert E>=transformed and len(set(m.values()))==len(V)
            return m,transformed,loops
    return None,None,loops
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--size',type=int,choices=(30,60,90,120),required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    R=[x for x in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if x['source_family']=='RCPSP-SM' and x['source_instance'].startswith(f'j{a.size}')]
    assert len(R)==100
    G=grammar(json.loads(content(a.root/'rcpsp-sm-structs.json',STRUCTS)))
    f=a.root/f'j{a.size}.sm.zip';content(f,ARCH[a.size]);cnt=Counter();cases={}
    with ZipFile(f) as z:
        ns={n.rsplit('/',1)[-1]:n for n in z.namelist()}
        for r in R:
            k=r['source_instance']
            if k not in ns:cnt['missing_canonical']+=1;continue
            raw=z.read(ns[k]);C,V,E=canonical(raw,a.size+2)
            Q,why=render(r['problem_text'],G,a.size+2)
            if why:cnt[why]+=1;continue
            m,et,search=subset_match((C,V,E),Q)
            if m is None:cnt['no_verified_subgraph_mapping']+=1;continue
            rr=reaches(V,et);lost=E-et
            mat=sum(v not in rr[u] and u!=min(V) and v!=max(V) for u,v in lost)
            cnt['complete_render' if not lost else 'missing_render_edges']+=1
            cnt['cases_with_material']+=int(mat>0);cnt['missing_edges']+=len(lost);cnt['material_edges']+=mat
            cases[k]=dict(edges_missing=len(lost),material=mat,source_bks=r['bks'],subgraph_search_states=search)
    atomic(a.out,dict(route='rcpsp_anchored_scope_by_size',size=a.size,rows=len(R),counts=cnt,cases=cases,
      notes='Proved capacity-compatible vertex/profile bijection and verified rendered precedence graph is a canonical subgraph. Material counts exclude transitive and standard milestone-implied edges. Numeric benchmark remains generated text. No optimization result inferred.'))
if __name__=='__main__':main()
