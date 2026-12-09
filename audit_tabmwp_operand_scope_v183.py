"""Standalone natural table-to-operands scope, not a relaxation of V182."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_tabmwp_goal_scope_v182 import SOURCE, SHA, TRANS, norm, number, source_split, table
from experiment_queue import atomic

RX=re.compile(r'([0-9]+)\s*([+*-])\s*([0-9]+)\s*=\s*([0-9]+)[.]?')
OPS={'+':lambda a,b:a+b,'-':lambda a,b:a-b,'*':lambda a,b:a*b}
GATE={'train':(180,20),'dev':(48,6)}
HEAD_NUM=re.compile(r'\d+(?:[.,]\d+)*')
def masked(s):return HEAD_NUM.sub('#',norm(s))

def make(row):
    if row['ques_type']!='free_text':return 'nonfree',None
    t=table(row['table'])
    nv=[]; mapping=defaultdict(list)
    for i,line in enumerate(t):
        for j,s in enumerate(line):
            value=number(s)
            if value is None:continue
            if value.denominator!=1 or not 0<=value<=20000 or len(nv)>=30:
                return 'unsupported_candidate_values',None
            k=len(nv)
            # Header/row labels may themselves be numeric. They are included as distractors, not dropped.
            nv.append((i,j,int(value),line[0],t[0][j] if len(t[0])>j else ''))
            mapping[int(value)].append(k)
    if len(nv)<3:return 'trivial_inventory',None
    lines=[line.translate(TRANS).strip() for line in row['solution'].splitlines() if '=' in line]
    if len(lines)!=1 or not (m:=RX.fullmatch(lines[0])):return 'unverified_single_equation',None
    x,op,y,z=m.groups();x=int(x);y=int(y);z=int(z)
    if OPS[op](x,y)!=z or number(row['answer'])!=z:return 'verification_mismatch',None
    if x==y or len(mapping[x])!=1 or len(mapping[y])!=1:return 'ambiguous_physical_operands',None
    ij=(mapping[x][0],mapping[y][0])
    if op in '+*':ij=tuple(sorted(ij))
    return None,dict(table=t,question=row['question'],cells=nv,ij=ij,op=op,answer=z)

def cohort(root):
    raw={s:source_split(root,s) for s in GATE}; train=raw['train']
    train_tables={table(x['table']) for x in train.values()}
    train_question_patterns={masked(x['question']) for x in train.values()}
    cohort={}; summary={}
    for split,rr in raw.items():
        eligible=[];bad=Counter(); seen=set()
        for id,row in sorted(rr.items()):
            if split=='dev':
                if table(row['table']) in train_tables:bad['train_table_overlap']+=1;continue
                if masked(row['question']) in train_question_patterns:bad['train_question_pattern_overlap']+=1;continue
            reason, rec=make(row)
            if rec is None:bad[reason]+=1;continue
            key=rec['table']
            if key in seen:bad['one_per_table']+=1;continue
            eligible.append(dict(rec,id=id));seen.add(key)
        assert len(eligible)+sum(bad.values())==len(rr)
        rr=eligible;ops=Counter(x['op'] for x in rr)
        n,m=GATE[split]
        summary[split]=dict(candidate_tables=len(rr),ops=ops,eligible=len(rr)>=n and all(ops[k]>=m for k in OPS),
                            rejected=bad,seal=sha256(json.dumps(rr,sort_keys=True).encode()).hexdigest())
        cohort[split]=rr
    return cohort,dict(result=summary,fit_eligible=all(c['eligible'] for c in summary.values()),
                      source_commit=SOURCE,source_sha256=SHA,gates=GATE,
                      scope='Single grounded integer operation. DEV table and digit-masked full-question pattern disjoint; not a same-context or multi-step test.')

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,cohort(a.source)[1])
