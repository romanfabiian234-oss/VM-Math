"""Count cross-corpus collisions between unit words and archive numeric scales."""
import argparse
from collections import Counter
from pathlib import Path
import re
from experiment_queue import atomic
from scale_specialist_v133 import load,finqa


def main(a):
    _,tat,prior=load(a)
    external=finqa(a,prior)
    p=re.compile(r'\bpercent(?:age|ages)?\b|%',re.I)
    c=Counter((source,tag,bool(p.search(q))) for source,rows in [('tat_dev',tat),('finqa_dev',external)]
              for q,tag,_ in rows)
    q={f'{name}/multiplier_{100 if tag else 1}/percent_cued_{str(cue).lower()}':n
       for (name,tag,cue),n in sorted(c.items())}
    atomic(a.out,dict(counts=q,scope='explicit cue counting; no weights, no FinQA TEST, no proof of ambiguous individual prompts'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','source','finqa'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    main(p.parse_args())
