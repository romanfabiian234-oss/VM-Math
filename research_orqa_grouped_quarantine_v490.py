"""Expert ORQA own-source scope admission and overlap safeguards. No scoring or fit."""
import argparse,json
from hashlib import sha256
from pathlib import Path
from collections import defaultdict,Counter
from research_held_overlap_v480 import norm,ranking
from audit_nl4opt_bound_scope_v246 import PINS
from experiment_queue import atomic

OR={'test':'1568ae5165e3cc0ae81efba844500b19cc156e0782d171f4e07fb422a3381703',
    'validation':'9d2456bcc239a5527f8d7beb3da82249b82043df80405d73bc4485df1bf65ae2'}
def read(root,split):
    path=root/(split+'.jsonl');b=path.read_bytes();assert sha256(b).hexdigest()==OR[split]
    return [json.loads(z) for z in b.splitlines() if z.strip()]
def root_hash(s):return sha256(s.encode()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--orqa',type=Path,required=True)
    p.add_argument('--optibench',type=Path,required=True);p.add_argument('--nl4opt',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    groups={}; row_counts={}
    fields={'CONTEXT','OPTIONS','QUESTION','QUESTION_TYPE','REASONING','TARGET_ANSWER'}
    for split in OR:
        rows=read(a.orqa,split);contexts=defaultdict(list); quarantined=Counter(); kept=[]
        for i,r in enumerate(rows):
            assert set(r)==fields and len(r['OPTIONS'])==4 and 0<=r['TARGET_ANSWER']<4
            options=[' '.join(q.split()).casefold() for q in r['OPTIONS']]
            if len(set(options))!=len(options):
                flag='identical_correct_and_distractor' if options.count(options[r['TARGET_ANSWER']])>1 else 'distractor_only_duplicate'
                quarantined[flag]+=1
                continue
            kept.append(r)
            contexts[' '.join(r['CONTEXT'].split())].append(i)
        eligible=Counter()
        for ctx,x in contexts.items():
            g=[rows[i] for i in x]
            eligible['count_distinct_question_types_at_least_two']+=len({r['QUESTION_TYPE'] for r in g})>=2
            eligible['more_than_one_grounded_question']+=len({r['QUESTION'] for r in g})>=2
        ans=Counter(r['TARGET_ANSWER'] for r in kept)
        row_counts[split]=dict(rows=len(rows),admitted_rows=len(kept),quarantined=dict(quarantined),exact_normalized_contexts=len(contexts),same_context_question_ranges=[min(map(len,contexts.values())),max(map(len,contexts.values()))],
          question_types=Counter(r['QUESTION_TYPE'] for r in kept),target_positions=ans,
          nonempty_reasoning_fields=sum(bool(r['REASONING'].strip()) for r in kept),
          actual_nonplaceholder_reasoning=sum(bool(r['REASONING'].strip()) and r['REASONING'].strip()!='{reasoning}' for r in kept),**eligible)
        groups[split]=contexts
    old=[]
    ob=a.optibench.read_bytes();assert sha256(ob).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    old+= [('optibench',[r['question'] for r in json.loads(ob)])]
    for k,h in PINS.items():
        raw=(a.nl4opt/(k+'.jsonl')).read_bytes();assert sha256(raw).hexdigest()==h
        old.append((k,[next(iter(json.loads(v).values()))['document'] for v in raw.splitlines()]))
    t=list(groups['test'])
    masked=[norm(ctx,True) for ctx in t];old.append(('orqa_validation',list(groups['validation'])))
    flagged=set();overlap={}
    for typ,src in old:
        exact={tuple(norm(s,False)) for s in src}
        matched={i for i,ctx in enumerate(t) if tuple(norm(ctx,False)) in exact}
        feat=[norm(s,True) for s in src]
        marked={i for s,c,n,i,j in ranking(masked,feat) if s>=.25 or (c>=.60 and n>=8)}
        flagged|=matched|marked
        overlap[typ]={'exact_contexts':len(matched),'flags':len(marked)}
    ids=sorted((i for i in range(len(t)) if i not in flagged and len(groups['test'][t[i]])>=3),
               key=lambda i:root_hash('V489 holdout context '+t[i]))[:5]
    # Local identifiers for frozen follow-up, no raw scenarios or option labels exported.
    sample=[dict(context_sha=root_hash(t[i]),questions=groups['test'][t[i]]) for i in ids]
    atomic(a.out,dict(route='expert_same_context_admission',scope=row_counts,across_sources=overlap,
          cross_split_exact_contexts=len(set(groups['test'])&set(groups['validation'])),
          flagged_union_contexts=len(flagged),frozen_group_sample=sample,
          notes='These are author option labels. Test reasoning field may be blank; unique contexts not same as independent templates. No learned training or evaluation used in admission.'))
if __name__=='__main__':main()
