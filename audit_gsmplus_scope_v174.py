"""Pinned source eligibility census, no training, outputs aggregates only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_grounded_dag_scope_v79 import norm, read, TEST, TEST_SHA256
from experiment_queue import atomic
from vm_gsm8k_grounded_dag_v79 import screen, SOURCE_PATH, SOURCE_SHA256

PLUS_SHA='6653b4b941956da12ba0af2eae660800db13a901123553b163b77be2d20eb7d5'
PLUS_COMMIT='3474129ec12fcd3e8ac08cb037aca1928efca98c1'
FAMILIES=('distraction insertion','problem understanding')
MINIMUM=24

def physical(row):
    return [int(row['prompt'][a:b]) for a,b in row['numeric_char_spans']]

def value_plan(row):
    vals=physical(row)
    def ref(ref):
        key,i=ref
        return (key,vals[i] if key=='raw' else i)
    return [(n['op'],ref(n['left']),ref(n['right'])) for n in row['path']]

def check_raw(text):
    return bool(re.fullmatch(r'[0-9]{1,6}',text))

def census(path, source_sha=PLUS_SHA, count=2400, exclude_seeds=(), pair_sink=None):
    train=read(SOURCE_PATH,SOURCE_SHA256,7473); test=read(TEST,TEST_SHA256,1319)
    raw=read(path,source_sha,count)
    plus=[r for r in raw if r["seed_question"] not in exclude_seeds]
    tr={norm(r['question'],True) for r in train}
    official={r['question']:r['answer'] for r in test}
    reject=defaultdict(Counter); eligible=defaultdict(list); item_seen=set()
    for i,r in enumerate(plus):
        family=r['perturbation_type']
        if family not in FAMILIES: continue
        q, seed = r['question'],r['seed_question']
        y,s=r['answer'],r['seed_answer']
        if seed not in official:
            reject[family]['unlinked_official_test_seed']+=1;continue
        if norm(q,True) in tr or norm(seed,True) in tr:
            reject[family]['masked_train_overlap']+=1;continue
        if norm(q)==norm(seed):
            reject[family]['unchanged_text']+=1;continue
        if not (check_raw(y) and check_raw(s) and y==s):
            reject[family]['changed_or_noninteger_answer']+=1;continue
        if (family,seed) in item_seen:
            reject[family]['duplicate_seed_in_family']+=1;continue
        item_seen.add((family,seed))
        a,b=screen(dict(question=seed,answer=official[seed]),i)
        if b is None:
            reject[family]['seed_'+a]+=1;continue
        # Use the authors' marked equations only; never infer a missing operation.
        label=r['solution'].split('####',1)[0].rstrip()+'\n#### '+y
        a,c=screen(dict(question=q,answer=label),i)
        if c is None:
            reject[family]['altered_'+a]+=1;continue
        if value_plan(b)!=value_plan(c) or b['answer']!=int(y):
            reject[family]['plan_changed']+=1;continue
        if family=='distraction insertion':
            delta=Counter(physical(c))-Counter(physical(b))
            shared=Counter(physical(b))<=Counter(physical(c))
            used=set(physical(c)[k] for k in c['provenance']['used_raw'])
            if not shared or not (set(delta)-used):
                reject[family]['no_distinct_unused_added_number']+=1;continue
        eligible[family].append((i,sha256(seed.encode()).hexdigest(),b,c))
    family_results={}
    for family in FAMILIES:
        rr=eligible[family]
        if pair_sink is not None:
            pair_sink[family]=tuple((i,g,b,c) for i,g,b,c in rr if max(width(b),width(c))<=127)
        u=len({g for _,g,b,c in rr if max(width(b),width(c))<=127})
        depth=Counter(len(b['path']) for _,_,b,c in rr if max(width(b),width(c))<=127)
        seal=sha256(json.dumps([(i,g,value_plan(b),value_plan(c)) for i,g,b,c in rr if max(width(b),width(c))<=127],
                 separators=(',',':')).encode()).hexdigest()
        family_results[family]=dict(eligible_without_range_cap=len(rr),eligible_cap_127=u,
                                    depth_cap_127=depth,rejected=reject[family],cap_127_seal=seal)
        assert len(rr)+sum(reject[family].values())==sum(r['perturbation_type']==family for r in plus)
    critical=[r for r in plus if r['perturbation_type']=='critical thinking']
    return dict(source_commit=PLUS_COMMIT,source_sha256=source_sha,rows=len(plus),minimum_unique_pairs_per_family=MINIMUM,
                family_results=family_results,fit_allowed=False,
                evaluate_eligible=all(r['eligible_cap_127']>=MINIMUM for r in family_results.values()),
                critical_thinking=dict(rows=len(critical),authors_marked_no_answer=sum(r['answer']=='None' for r in critical),
                                       cases_with_marked_calculations=sum('<<' in r['solution'] for r in critical)),
                scope='Official GSM8K TEST seeds perturbed by GSM-Plus; not an independent corpus nor independent semantic review. No held raw text exported.')

def width(row):
    return row['provenance']['max_visible_or_trace']

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,census(a.source))
