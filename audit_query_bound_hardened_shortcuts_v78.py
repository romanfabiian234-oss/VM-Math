"""TRAIN-only V76/V73 surface shortcuts, no model or independent panel access."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re

from audit_event_decision_shortcuts_v74 import explicit_prediction, score
from vm_event_decision_role_data_v73 import training_rows as v73
from vm_query_bound_event_data_v76 import training_rows as v76

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]")
CUES = ('approved','turned down','queued for later')
DRAFT = re.compile(r'\b(\w+) was draft-marked ('+'|'.join(CUES)+r'):|\bDraft (\w+) \(('+'|'.join(CUES)+r')\):')
FINAL = re.compile(r'\b(\w+) was ('+'|'.join(CUES)+r')\b')
NUM = re.compile(r'[0-9]+')
BOUNDARY = 'The final decision replaced the draft: '
QUERY_RULES = ('^For the change that went ahead|^Under the board.s actual choice|^Following the action staff took',
               'discarded|refusal|vetoed',
               'queued trial|scheduled trial|pending test')


def query_role(row):
    hits=[i for i,p in enumerate(QUERY_RULES) if re.search(p,row['question'])]
    return hits[0] if len(hits)==1 else None


def inspect(row):
    lead, roster=row['body'].split(BOUNDARY)
    nums=list(NUM.finditer(lead))
    clauses=lead.split('.')
    draft={}
    for clause in clauses:
        m=DRAFT.search(clause)
        if not m: continue
        nums_local=NUM.findall(clause)
        if len(nums_local)!=1: raise ValueError('draft options require one physical digit')
        name=m[1] or m[3]
        label=m[2] or m[4]
        idx=[i for i,n in enumerate(nums) if n[0]==nums_local[0]]
        if len(idx)!=1 or name in draft: raise ValueError('ambiguous option')
        draft[name]=(CUES.index(label),idx[0])
    finals=[(name,CUES.index(label),len(lead+BOUNDARY)+m.start(2))
            for m in FINAL.finditer(roster) for name,label in [m.groups()]]
    role=query_role(row)
    if len(nums)!=5 or len(draft)!=3 or len(finals)!=3 or role is None:
        raise ValueError('unexpected frozen V76 geometry')
    matched=[(name,pos) for name,label,pos in finals if label==role]
    if len(matched)!=1: raise ValueError('cannot isolate final status phrase')
    name, final_offset=matched[0]
    offsets=[m.start() for m in re.finditer(r'(?<!\w)'+CUES[role]+r'(?!\w)',row['body'])]
    def nearest(pos):
        return min(range(len(nums)),key=lambda i:(abs(nums[i].start()-pos),i))
    # Distance baseline anchors the physically closest mention to ANY literal role cue,
    # without decoding alias or distinguishing final and provisional decisions.
    near_any=min(((abs(n.start()-offset),i) for i,n in enumerate(nums) for offset in offsets))[1]
    final_rank=[n for n,_,_ in finals].index(name)
    numeric_slots=sorted(i for _,i in draft.values())
    local=[i for label,i in draft.values() if label==role]
    return dict(join_alias=draft[name][1],nearest_any_cue=near_any,nearest_final_cue=nearest(final_offset),
                draft_cue_only=local[0],project_final_roster_rank_onto_event_print_order=numeric_slots[final_rank],
                query_literal_status=role,query_tokens=len(TOKEN.findall(row['question'])),
                prompt_tokens=len(TOKEN.findall(row['prompt'])),digit_width=len(nums))


def audit(seed):
    rows=v76(seed)
    base=v73(seed)
    if any((r['id'],r['final_number_index'])!=(b['id'],b['final_number_index']) for r,b in zip(rows,base,strict=True)):
        raise ValueError('labels not matched to V73 source')
    pred=[inspect(r) for r in rows]
    methods={k:score(rows,[x[k] for x in pred]) for k in tuple(pred[0])[:5]}
    methods['v73_original_explicit_clause_join']=score(base,map(explicit_prediction,base))
    methods['v74_unmodified_old_rules_on_v76']=score(rows,map(explicit_prediction,rows))
    lengths=Counter((p['query_tokens'],r['goal_role']) for p,r in zip(pred,rows,strict=True))
    # Leave complete parent pairs out when assessing query-length-only role prediction.
    global_length=Counter(lengths)
    length_correct=0
    for i in range(0,len(pred),2):
        own=Counter((p['query_tokens'],r['goal_role']) for p,r in zip(pred[i:i+2],rows[i:i+2],strict=True))
        for p,r in zip(pred[i:i+2],rows[i:i+2],strict=True):
            best=min(range(3),key=lambda j:(-(global_length[(p['query_tokens'],j)]-own[(p['query_tokens'],j)]),j))
            length_correct+=best==r['goal_role']
    return dict(seed=seed,rows=len(rows),methods=methods,
                literal_query_status_matches=sum(p['query_literal_status']==r['goal_role'] for p,r in zip(pred,rows,strict=True)),
                query_length_leave_parent_out_status_correct=length_correct,
                query_length_status_joint={f'{n}:{s}':c for (n,s),c in sorted(lengths.items())},
                digit_width=Counter(p['digit_width'] for p in pred),
                prompt_token_range=[min(p['prompt_tokens'] for p in pred),max(p['prompt_tokens'] for p in pred)],
                v73_prompt_token_range=[min(len(TOKEN.findall(r['prompt'])) for r in base),max(len(TOKEN.findall(r['prompt'])) for r in base)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    path=p.parse_args().out
    path.write_text(json.dumps({'scope':'v76_and_matched_v73_train_only','seeds':[audit(s) for s in (37,83)]},indent=2,sort_keys=True)+'\n')
