"""Count physically localized GSM8K TRAIN arithmetic pairs without creating labels."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from experiment_queue import atomic
from vm_gsm8k_one_step_supervision import SOURCE_SHA256,first_calculation_observations

# A conservative text boundary for an aggregate diagnostic, not a reasoner.
BOUNDARY=re.compile(r'[.!?]+(?=\s|$)')
DIGIT=re.compile(r'[0-9]+')


def physically_grouped(text,spans,i,j):
    n=[m.span() for m in DIGIT.finditer(text)]
    if tuple(map(tuple,spans))!=tuple(n):raise ValueError('raw digit/trace span mismatch')
    a,b=sorted([n[i],n[j]])
    end_question=[m for m in BOUNDARY.finditer(text) if '?' in m.group()]
    boundaries=list(BOUNDARY.finditer(text))
    sentence_after=[]
    for x in (a,b):
        sentence_after.append(next((z for z in boundaries if z.start()>=x[1]),None))
    in_same_sentence=sentence_after[0]==sentence_after[1]
    before_question=(all(x is None or '?' not in x.group() for x in sentence_after)
                     and len(end_question)<=1)
    if in_same_sentence:
        last_stop=max([m.end() for m in boundaries if m.end()<=a[0]],default=0)
        next_stop=sentence_after[0]
        interval=(last_stop,next_stop.start() if next_stop else len(text))
        same_count=sum(interval[0]<=d[0] and d[1]<=interval[1] for d in n)
    else:same_count=None
    return dict(same_sentence=in_same_sentence and before_question,cross_or_question=not(in_same_sentence and before_question),
                exact_two_in_same_sentence=in_same_sentence and before_question and same_count==2,
                raw_order_reversed=n[i][0]>n[j][0])


def run(a):
    c=process_time()
    if sha256(a.source.read_bytes()).hexdigest()!=SOURCE_SHA256:raise ValueError('official TRAIN seal mismatch')
    rows=first_calculation_observations(source=a.source,limit=127)
    if len(rows)!=596 or len({r['id'] for r in rows})!=596:raise ValueError('fixed V24/V27 scope changed')
    counts=defaultdict(Counter)
    for r in rows:
        i,o,j=r['plan']
        v=physically_grouped(r['text'],r['numeric_char_spans'],i,j)
        for k in ('total',o):counts[k].update(dict(rows=1,**v))
    if sum(v['rows'] for k,v in counts.items() if k!='total')!=596:
        raise RuntimeError('operation distribution changed')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,source_sha256=SOURCE_SHA256,scope='official TRAIN first annotated calculation only',
       cpu_seconds=process_time()-c,methodology='aggregate physical span diagnostic only. Neither sentence locality nor order proves semantic event attribution. Raw question text and per-row details omitted.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
