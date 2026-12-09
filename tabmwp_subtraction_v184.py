"""Independent TEST subtraction-only natural grounding; strict data gate."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from audit_tabmwp_goal_scope_v182 import SOURCE,source_split,table
from audit_tabmwp_operand_scope_v183 import make,masked
from experiment_queue import atomic

TEST_SHA='c47607dad36477725087cb4e5317fe1e89a69dfed404eca430673bda36fda45c'
GATE=(200,48)
def load(root, held):
    train=source_split(root,'train')
    if not held:
        exclude_tables=set();exclude_queries=set();source=train
    else:
        dev=source_split(root,'dev')
        exclude_tables={table(x['table']) for rr in (train,dev) for x in rr.values()}
        exclude_queries={masked(x['question']) for rr in (train,dev) for x in rr.values()}
        raw=(root/'test.json').read_bytes()
        if sha256(raw).hexdigest()!=TEST_SHA:raise ValueError('TEST digest')
        source=json.loads(raw)
        if len(source)!=7686:raise ValueError('TEST size')
    selected=[];seen=set();bad=Counter()
    for id,row in sorted(source.items()):
        if table(row['table']) in exclude_tables:bad['prior_table']+=1;continue
        if masked(row['question']) in exclude_queries:bad['prior_question_pattern']+=1;continue
        err,data=make(row)
        if data is None:bad[err]+=1;continue
        if data['op']!='-':bad['not_subtraction']+=1;continue
        if data['table'] in seen:bad['duplicate_table']+=1;continue
        seen.add(data['table']);selected.append(dict(data,id=id))
    assert len(source)==len(selected)+sum(bad.values())
    h=sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()
    return selected,dict(total=len(source),kept=len(selected),rejected=bad,seal=h)

def preflight(root):
    _,tr=load(root,False); _,te=load(root,True)
    return dict(train=tr,test=te,fit_eligible=tr['kept']>=GATE[0] and te['kept']>=GATE[1],
                gate=GATE,source_commit=SOURCE,test_source_sha256=TEST_SHA)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,preflight(a.source))
