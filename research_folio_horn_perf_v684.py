"""Measure real-source batching including CNF compilation, not just kernel time."""
import argparse
import json
from pathlib import Path
import statistics
from time import process_time_ns
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID, LICENSE, content
from research_folio_exact_monadic_v563 import independent, parse, polarity
from research_folio_horn_backend_v683 import compile_rows, conflicts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    compiled=[]
    for line in (a.source/'validation.jsonl').read_text().splitlines():
        r=json.loads(line)
        if len(r['premises'])!=len(r['premises-FOL']):
            continue
        try:
            fs=tuple(parse(s) for s in r['premises-FOL']);q=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        for qs in ((),(q,),(polarity(q,True),)):
            cl=compile_rows(fs+qs)
            if cl is not None:
                compiled.append((fs,qs,cl))
    t_compile=[];t_batch=[];t_repeated=[]
    tests=0
    for _ in range(3):
        totc=totb=totr=0
        for fs,qs,pre in compiled:
            n=len(fs)
            start=process_time_ns();cl=compile_rows(fs+qs);totc+=process_time_ns()-start
            start=process_time_ns();bits=conflicts(cl,n);totb+=process_time_ns()-start
            start=process_time_ns()
            expected=[independent((fs[:i]+fs[i+1:] if i<n else fs)+qs) for i in range(n+1)]
            totr+=process_time_ns()-start
            assert all(v is not None and (not v)==bool(bits&(1<<i)) for i,v in enumerate(expected))
            tests+=len(expected)
        t_compile.append(totc);t_batch.append(totb);t_repeated.append(totr)
    atomic(a.out,dict(route='horn_batched_real_source_perf',compiled_batches=len(compiled),
        independent_checks=tests//3,runs=3,median_compile_ns=statistics.median(t_compile),
        median_batched_execution_ns=statistics.median(t_batch),
        median_compile_plus_execution_ns=statistics.median([x+y for x,y in zip(t_compile,t_batch)]),
        median_repeated_monadic_type_search_ns=statistics.median(t_repeated)))
if __name__=='__main__':main()
