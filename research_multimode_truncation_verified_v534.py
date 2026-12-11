"""Verify the multimode template truncation by exact counterfactual rendering."""
import argparse,json,re
from pathlib import Path
from string import Formatter
from zipfile import ZipFile
from collections import Counter
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_multimode_fixed_milestones_v529 import ARC,STRUCT,canon,grammar,extract,match
from research_rcpsp_dropped_edges_v518 import can_succ,named
from research_rcpsp_milestone_v520 import norm,readings
SRC='a65e849ee758d4dd6cd2172cd68ea57d599808e31f9a54e5f4d741902b7130e3'

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    source=content(a.root/'rcpsp-mm-render-source.txt',SRC).decode()
    assert re.search(r'"successor_lower"\s*:\s*_lower_form\(successor_names\[0\]\)',source) and re.search(r'"successor_list"\s*:\s*oxford_join\(successor_names\)',source)
    obj=json.loads(content(a.root/'rcpsp-mm-structs.json',STRUCT));G=grammar(obj)
    multi=obj['precedence']['multi'];bad=[t for t in multi if 'successor_list' not in {n for _,n,_,_ in Formatter().parse(t) if n}]
    assert len(bad)==1
    data=[r for r in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if r['source_family']=='RCPSP-MM']
    by={};unresolved=[]
    for n in (10,20,30):
        f=a.root/f'j{n}.mm.zip';content(f,ARC[n]);counts=Counter()
        with ZipFile(f) as z:
            ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
            for r in data:
                k=r['source_instance']
                if not k.startswith(f'j{n}'):continue
                raw=z.read(ns[k]);C=canon(raw,n);T,err=extract(r['problem_text'],G,n);assert T and not err
                mp,E=match(C,T);assert mp
                missing=C[2]-E
                if not missing:continue
                counts['cases']+=1;su=can_succ(raw);nm={y:x for x,y in mp.items()}
                clauses=[norm(s) for s in r['problem_text'].splitlines() if readings(s.strip(),G['precedence'])]
                for u,v in missing:
                    got=su[u];first=nm[got[0]];parent=nm[u];counts['lost_edges']+=1
                    actual=norm(bad[0].format(predecessor=parent,successor=first,successor_lower=first.lower()))
                    if len(got)>1 and v in got[1:] and actual in clauses and not any(named(x,parent) and named(x,nm[v]) for x in clauses):
                        counts['loss_matching_template_signature']+=1
                    else:unresolved.append((n,k,u,v))
        by[str(n)]=dict(counts)
    atomic(a.out,dict(route='multimode_successor_template_signature',template_count=len(multi),bad_count=len(bad),by_size=by,
         n_unresolved=len(unresolved),unresolved_sample=unresolved[:15],
         notes='Exact string signature checked only in typed precedence clauses. Pinned source inspected but never executed. No source or user contact, no benchmark fix submitted.'))
if __name__=='__main__':main()
