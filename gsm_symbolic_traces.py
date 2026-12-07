"""Conservative diagnostic of explicitly written dimensional-free solution steps."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

from expression_eval import Unsupported,execute,parse
from gsm_symbolic_probe import FILES,NUMBER,REF,ROOT
from gsm8k_probe import gold_answer

EXPR=re.compile(r'[0-9+\-*/(). \t]{1,200}')


def step(line):
    line=line.rpartition(':')[-1].strip()
    if line.endswith('.'):
        line=line[:-1]
    if line.count('=')!=1:
        return None
    expr,value=map(str.strip,line.split('=',1))
    if not EXPR.fullmatch(expr) or not NUMBER.fullmatch(value):
        return None
    try:
        return execute(parse(expr),Fraction),Fraction(value)
    except (Unsupported,ArithmeticError,ValueError):
        return None


def run(root,out):
    wall,cpu=perf_counter(),process_time()
    aggregate={}
    for kind,(file,n,expected) in FILES.items():
        raw=(root/file).read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError('benchmark bytes changed')
        counters=Counter(rows=0,some_bare_step=0,any_mismatch=0,all_parsed_steps_correct=0,
                         parseable_steps=0,mismatched_steps=0,matched_steps=0,
                         last_parseable_equals_gold=0,rows_with_equations=0,equation_lines=0)
        for line in raw.splitlines():
            record=json.loads(line)
            text=record['answer']
            intermediate=text.rsplit('####',1)[0].splitlines()
            refs=[step(l) for l in intermediate]
            refs=[p for p in refs if p is not None]
            equations=sum('=' in p for p in intermediate)
            counters['rows']+=1
            counters['rows_with_equations']+=bool(equations)
            counters['equation_lines']+=equations
            if refs:
                counters['some_bare_step']+=1
                counters['parseable_steps']+=len(refs)
                miss=sum(a!=b for a,b in refs)
                counters['mismatched_steps']+=miss
                counters['matched_steps']+=len(refs)-miss
                counters['any_mismatch']+=bool(miss)
                counters['all_parsed_steps_correct']+=not miss
                counters['last_parseable_equals_gold']+=refs[-1][0]==gold_answer(text)
        if counters['rows']!=n:
            raise ValueError('benchmark row count changed')
        aggregate[kind]=dict(counters)
    out.write_text(json.dumps(dict(data=aggregate,source=ROOT,revision=REF,cpu_s=process_time()-cpu,
                               wall_s=perf_counter()-wall,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.data,a.out)
