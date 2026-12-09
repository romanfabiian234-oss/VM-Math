"""Qualification only: fixed facts, changed goal and physical source plan."""
import argparse
from collections import Counter
from pathlib import Path
import re

from audit_gsmplus_scope_v174 import PLUS_SHA, physical, value_plan, width
from audit_gsmplus_scope_v175 import FULL_SHA
from audit_grounded_dag_scope_v79 import norm,read,TEST,TEST_SHA256
from experiment_queue import atomic
from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH,SOURCE_SHA256, screen

ENDING=re.compile(r'(?<!\d)[.!](?=\s)')
FAMILIES=('reversing operation','adding operation')
GATE=24

def body(s):
    pos=list(ENDING.finditer(s))
    return norm(s[:pos[-1].end()]) if pos and s.rstrip().endswith('?') else None

def main(a):
    train=read(SOURCE_PATH,SOURCE_SHA256,7473)
    known={norm(r['question'],True) for r in train}
    originals={r['question']:r for r in read(TEST,TEST_SHA256,1319)}
    excluded={r['seed_question'] for r in read(a.mini,PLUS_SHA,2400)}
    inputs=[r for r in read(a.source,FULL_SHA,10552) if r['seed_question'] not in excluded]
    result={}
    for family in FAMILIES:
        reason=Counter(); partial=Counter(); passed=set(); rows=0
        for i,r in enumerate(inputs):
            if r['perturbation_type']!=family:continue
            rows+=1
            origin=r['seed_question']; new=r['question']
            if origin not in originals or norm(origin,True) in known or norm(new,True) in known:
                reason['unlinked_or_train_overlap']+=1;continue
            p,r1=screen(originals[origin],i)
            if r1 is None:
                reason['original_'+p]+=1;continue
            annot=r['solution'].split('####',1)[0].rstrip()+'\n#### '+r['answer']
            p,r2=screen(dict(question=new,answer=annot),i)
            if r2 is None:
                reason['altered_'+p]+=1;continue
            if max(width(r1),width(r2))>127 or any(s['op']=='/' for x in (r1,r2) for s in x['path']):
                reason['unsupported_value_or_operator']+=1;continue
            if r1['answer']==r2['answer'] or value_plan(r1)==value_plan(r2):
                reason['unchanged_answer_or_plan']+=1;continue
            partial['changed_verified_plan']+=1
            if physical(r1)!=physical(r2):
                reason['different_numeric_inventory_or_order']+=1;continue
            partial['same_numeric_inventory_and_order']+=1
            if not body(origin) or body(origin)!=body(new):
                reason['facts_text_not_identical']+=1;continue
            if origin in passed:
                reason['duplicate_seed']+=1;continue
            passed.add(origin)
        if rows!=len(passed)+sum(reason.values()):raise ValueError('count mismatch')
        result[family]=dict(rows=rows,strict_pairs=len(passed),diagnostic=partial,excluded=reason)
    eligible=all(f['strict_pairs']>=GATE for f in result.values())
    atomic(a.out,dict(minimum_pairs_per_family=GATE,eligible=eligible,result=result,
                      scope='New perturbation families, predeclared exact pre-question body and numeric inventory, no inference or training. Official TEST roots may overlap previously scored roots.'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--mini',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,));main(p.parse_args())
