"""Cross-check with independently grounded SAT and measure same-input Horn/Boolean terms."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_folio_boolean_types_v685 import Types
from research_folio_exact_monadic_v563 import parse, polarity, preds, solve
from research_folio_horn_backend_v683 import compile_rows, conflicts
from research_folio_quantifier_source_v562 import VALID, LICENSE, content


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    path=a.source/'validation.jsonl';content(path,VALID);content(a.source/'LICENSE',LICENSE)
    bins=Counter();timings=[];horn=[];repeated=[]
    for r in map(json.loads,path.read_text().splitlines()):
        if len(r['premises'])!=len(r['premises-FOL']):
            continue
        try:
            fs=tuple(map(parse,r['premises-FOL']));q=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        if len(set().union(*(preds(e) for _,_,e in fs+(q,))))>11:
            continue
        cl=[compile_rows(fs+t) for t in ((),(q,),(polarity(q,True),))]
        in_horn=all(x is not None for x in cl)
        bins['Horn_rows' if in_horn else 'non_Horn_rows']+=1
        for t,c in zip(((),(q,),(polarity(q,True),)),cl):
            T=Types(fs+t);s=T.sat(-1)
            assert s is not None and s==solve(fs+t)
            bins['full_grounded_SAT_checks']+=1
            if not in_horn:
                for j in sorted({0,len(fs)//2,len(fs)-1}) if fs else ():
                    s=T.sat(j)
                    assert s is not None and s==solve(fs[:j]+fs[j+1:]+t)
                    bins['new_coverage_grounded_deletion_checks']+=1
            if c is not None:
                horn.append((fs,t))
    for _ in range(5):
        ta=tb=0
        for fs,t in horn:
            n=len(fs)
            x=process_time_ns();T=Types(fs+t);a_out=[T.sat(i if i<n else -1) for i in range(n+1)];ta+=process_time_ns()-x
            x=process_time_ns();b_out=conflicts(compile_rows(fs+t),n);tb+=process_time_ns()-x
            assert all(v is not None and (not v)==bool((b_out>>i)&1) for i,v in enumerate(a_out))
        timings.append(ta);repeated.append(tb)
    atomic(a.out,dict(route='boolean_masks_grounded_crosscheck',counts=bins,shared_batches=len(horn),
        boolean_mask_cpu_ns=median(timings),horn_cpu_ns=median(repeated),
        scope='Five matched repeats, including compilation, excluding parsing. Grounded SAT samples all full queries and deterministically selected deletions on new rows.'))
if __name__=='__main__':
    main()
