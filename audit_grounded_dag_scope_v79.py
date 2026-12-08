"""Frozen official GSM8K TEST screen for end-to-end DAG evaluation only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from vm_gsm8k_grounded_dag_v79 import screen,SOURCE_PATH,SOURCE_SHA256,SOURCE_COMMIT
from audit_gsm8k_official_test_planners import TEST_SHA256

TEST=Path('/tmp/vm-gsm8k-official-test-3101c7d.jsonl')


def read(path,digest,total):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=digest:raise ValueError('unexpected official split byte identity')
    rows=list(map(json.loads,raw.splitlines()))
    if len(rows)!=total:raise ValueError('different official split size')
    return rows


def norm(p,mask=False):
    text=' '.join(p.casefold().split())
    return re.sub(r'[0-9]+','<num>',text) if mask else text


def cohort(source=SOURCE_PATH,test=TEST,*,division=False):
    c=process_time()
    train=read(source,SOURCE_SHA256,7473);tests=read(test,TEST_SHA256,1319)
    exact={norm(x['question']) for x in train};masked={norm(x['question'],True) for x in train}
    seen=set();refused=Counter();y=[];eligible=Counter()
    for i,r in enumerate(tests):
        text=r['question'];key=norm(text);m=norm(text,True)
        if key in exact:refused['official_train_text_overlap']+=1;continue
        if m in masked:refused['official_train_digit_masked_overlap']+=1;continue
        if key in seen:refused['within_test_duplicate']+=1;continue
        seen.add(key)
        why,row=screen(r,i)
        if row is None:refused[why]+=1;continue
        nums=[int(text[a:b]) for a,b in row['numeric_char_spans']]
        if not all(0<=x<=127 for x in (*nums,*row['trace'])):
            refused['above_experimental_value_range']+=1;continue
        if not division and any(step['op']=='/' for step in row['path']):
            refused['no_division_primary_experiment']+=1;continue
        y.append(dict(row,id=f'gsm8k-test-{i}',provenance=dict(row['provenance'],split='test')))
        eligible[len(row['path'])]+=1
    if len(y)+sum(refused.values())!=len(tests):raise ValueError('mismatched scope rows')
    seal=lambda a:sha256(json.dumps(a,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    return y,dict(results=dict(eligible=len(y),by_depth=eligible,rejected=refused),source_commit=SOURCE_COMMIT,
        raw_test_sha256=TEST_SHA256,raw_train_sha256=SOURCE_SHA256,cpu_seconds=process_time()-c,
        target_sha256=seal([(x['id'],x['path'],x['trace']) for x in y]),prompt_sha256=seal([x['prompt'] for x in y]),
        scope='exact physical-source data screen, TEST only; no model or raw rows output and no fit; no synonym-dedup promise')


if __name__=='__main__':
    from experiment_queue import atomic
    p=ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,cohort()[1])
