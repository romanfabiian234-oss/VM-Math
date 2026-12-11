"""Prove some objective discrepancies without using any published best-known value."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from random import Random
from collections import Counter
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import STRUCTS,canonical,grammar,render
from research_rcpsp_four_families_v524 import ARCH,subset_match
from research_rcpsp_dropped_edges_v518 import verified
from research_rcpsp_objective_witness_v519 import lower,walk

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--size',type=int,choices=(30,60,90,120),required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    audit=json.loads(a.audit.read_text())['cases'];g=grammar(json.loads(content(a.root/'rcpsp-sm-structs.json',STRUCTS)))
    R={x['source_instance']:x for x in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines())
       if x['source_family']=='RCPSP-SM' and x['source_instance'].startswith(f'j{a.size}')}
    f=a.root/f'j{a.size}.sm.zip';content(f,ARCH[a.size]);cnt=Counter();wins={};summary={};proofs={}
    with ZipFile(f) as z:
        ns={n.rsplit('/',1)[-1]:n for n in z.namelist()}
        for i,(k,rec) in enumerate(sorted(audit.items())):
            if not rec['material']:continue
            cnt['material_roots']+=1
            C,V,E=canonical(z.read(ns[k]),a.size+2);src=R[k];t,why=render(src['problem_text'],g,a.size+2)
            assert t and not why
            m,et,w=subset_match((C,V,E),t);assert m and len(E-et)==rec['edges_missing']
            s,f=min(V),max(V)
            anchor={(s,i) for i in V if i!=s}|{(i,f) for i in V if i!=f}
            E=E|anchor;et=et|anchor
            og,ot=lower(C,V,E);tx,tt=lower(C,V,et)
            assert og>=tx
            if og<=tx:continue
            cnt['lower_bound_weakened']+=1
            best,T,lb=walk(C,V,et,Random(a.size*50000+i),140 if a.size<=60 else 70)
            assert verified(C,V,et,T) and best>=tx
            info=dict(original_necessary_lower=og,rendered_necessary_lower=tx,rendered_verified_upper=best,
              still_valid_for_canonical=verified(C,V,E,T))
            summary[k]=info
            if best<og:
                assert not info['still_valid_for_canonical']
                wins[k]=info;proofs[k]=T;cnt['objective_difference_without_reference_key']+=1
    atomic(a.out.with_suffix('.private-witnesses.json'),proofs)
    atomic(a.out,dict(route='rcpsp_lower_upper_separation_no_reference_key',size=a.size,counts=cnt,proved=wins,screened_and_searched=summary,
      notes='Pure mathematical separation: rendered feasible upper bound is below a necessary original bound (critical-path or cumulative-energy). No published makespan used. Other cases are unresolved by this proof method.'))
if __name__=='__main__':main()
