"""Qualify matched train-only physical distractor insertion; output counts only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from experiment_queue import atomic
from vm_gsm8k_grounded_dag_v79 import NUM, TOKEN, MAX_NUMBERS, MAX_TOKENS, SOURCE_PATH, training_rows
from audit_grounded_dag_v79 import exact_reference, plan

PREFIXES=('At a different school a visitor carried {} blank envelopes.',
          'In a distant park a keeper counted {} spare buckets.',
          'At an unrelated shop a clerk labeled {} empty boxes.',
          'Meanwhile at another station a worker logged {} broken clocks.')
END=re.compile(r'(?<!\d)[.!](?=\s+[A-Z])')
GATE=240

def augment(row):
    base=row['prompt']; nums=[int(base[s:e]) for s,e in row['numeric_char_spans']]
    rng=random.Random(row['id']+'/distractor-v177')
    possible=[i for i in range(2,128) if i not in nums and i not in row['trace']]
    if len(nums)>=MAX_NUMBERS:return None
    val=rng.choice(possible)
    template=rng.choice(PREFIXES)
    targets=[0]+[m.end() for m in END.finditer(base)]
    # Prefer an interior sentence boundary when one is available, without moving a question.
    i=rng.choice(targets)
    def insert(value):
        raw=template.format(value)
        ins=raw+' ' if i==0 else ' '+raw
        text=base[:i]+ins+base[i:]
        toks=list(TOKEN.finditer(text))
        original=[(s+(s>=i)*len(ins),e+(s>=i)*len(ins)) for s,e in row['numeric_char_spans']]
        new=[m.span() for m in toks if NUM.fullmatch(m[0])]
        refs={j:new.index(span) for j,span in enumerate(original)}
        paths=[dict(op=n['op'],**{key:(('raw',refs[n[key][1]]) if n[key][0]=='raw' else n[key])
                                   for key in ('left','right')}) for n in row['path']]
        return text,new,paths,refs,len(toks)
    control=insert('some'); changed=insert(str(val))
    if max(control[4],changed[4])>MAX_TOKENS:return None
    for text,vv,path,_,_ in (control,changed):
        values=[int(text[s:e]) for s,e in vv]
        if exact_reference(plan(path,len(vv)),values)!=row['trace']:raise ValueError('physical alignment changed')
    if len(control[1])!=len(nums) or len(changed[1])!=len(nums)+1 or control[4]!=changed[4]:
        return None
    idx=next(j for j in range(len(changed[1])) if j not in changed[3].values())
    if any(n[x]==('raw',idx) for n in changed[2] for x in ('left','right')):raise ValueError('distractor labeled')
    return dict(control=control[0],changed=changed[0],control_path=control[2],changed_path=changed[2],
                distractor_slot=idx,interior=i>0,depth=len(row['path']))

def main(a):
    rr=training_rows(SOURCE_PATH,127,False); items=[]
    for r in rr:
        t=augment(r)
        if t is not None:items.append((r['id'],t))
    depths=Counter(r['depth'] for _,r in items)
    slots=Counter(r['distractor_slot'] for _,r in items)
    count=len(items)
    atomic(a.out,dict(original_rows=len(rr),eligible_rows=count,depths=depths,slots=slots,
                      interior=sum(r['interior'] for _,r in items),
                      fit_ready=(count>=GATE and all(depths[d]>=16 for d in (2,3,4))),
                      seal=sha256(json.dumps(items,sort_keys=True).encode()).hexdigest(),
                      scope='Official GSM8K TRAIN only. Matched control inserts same wording with a nonnumeric token. Authored injection templates, no raw text exported and no training.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,)); main(p.parse_args())
