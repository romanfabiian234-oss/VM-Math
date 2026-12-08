"""V101 TRAIN-only schedule/outcome-shape audit, not model telemetry."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from vm_text_digit_group_twins_v101 import MARKER,batch
from vm_text_digit_selection_data_v99 import RAW

TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]")


def family(text):
    return ' '.join('<n>' if t.isdigit() else t for t in TOKEN.findall(text.lower()))


def summarize(seed, include_internal_sets=False):
    domains=Counter(); widths=Counter(); intent=Counter(); amounts=Counter()
    sizes=Counter(); receipts=Counter(); role_widths=Counter(); token_width=Counter()
    presentations=Counter(); parent_ids=set(); prompts=set(); bodies=set()
    families=Counter(); actions=Counter(); digest=sha256()
    for step in range(600):
        rows=batch(seed,step,24)
        assert len(rows)==24
        digest.update(json.dumps(rows,sort_keys=True,separators=(',',':')).encode())
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            if a['pair_id']!=b['pair_id'] or a['pair_id'] in parent_ids:
                raise AssertionError('duplicate/invalid parent')
            parent_ids.add(a['pair_id'])
            aa,ap,aq=a['prompt'].partition(MARKER)
            ba,bp,bq=b['prompt'].partition(MARKER)
            if not ap or not bp or aa!=ba or a['values']!=b['values'] or a['intent']!=b['intent']:
                raise AssertionError('paired invariant')
            if aq.count(a['group'])!=1 or aq.replace(a['group'],b['group'])!=bq:
                raise AssertionError('expected precisely one group-name replacement')
            if a['answer_index']==b['answer_index'] or a['values'][a['answer_index']]==b['values'][b['answer_index']]:
                raise AssertionError('pair requires distinct answers and physical targets')
            if not all(x!=y for x,y in zip(a['eligible'],b['eligible'],strict=True)):
                raise AssertionError('full group complement failed')
            receipts['full_body_question_alias_complement']+=1
            wrappers=family(aa)
            families[wrappers]+=1
            bodies.add(aa)
            actions[(a['intent'],len(a['values']),tuple(a['eligible']))]+=1
            sizes[f'{sum(a["eligible"])}:{sum(b["eligible"])}']+=1
            presentations['original_v99_query_first']+=not a['id'].endswith('-flip')
            presentations['first_physical_target_earlier']+=a['answer_index']<b['answer_index']
            clauses=[c for c in aa.lower().split('.') if RAW.search(c)]
            for x in (a,b):
                domain=x['domain']; group=x['group'].lower(); vals=x['values']; mask=x['eligible']
                assert len(clauses)==len(vals) and all(len(RAW.findall(c))==1 for c in clauses)
                raw=list(map(int,RAW.findall(x['prompt'])))
                assert raw==vals
                domains[domain]+=1; widths[len(vals)]+=1; intent[x['intent']]+=1
                token_width[len(TOKEN.findall(x['prompt']))]+=1
                role_widths[sum(mask)]+=1
                amounts.update(len(str(v)) for v in vals)
                prompts.add(x['prompt'])
                attested=[group in c for c in clauses]
                if attested!=mask:
                    raise AssertionError('query alias and attested roles disagree')
                ids=sorted((i for i,ok in enumerate(mask) if ok),key=lambda i:(vals[i]*(-1 if x['intent'] else 1),i))
                if ids[0]!=x['answer_index']:
                    raise AssertionError('target does not follow source physical values')
                receipts['global_extreme_is_wrong']+=min(range(len(vals)), key=lambda i:(vals[i]*(-1 if x['intent'] else 1),i))!=ids[0]
                receipts['earliest_eligible_is_correct']+=min(ids)==ids[0]
                receipts['target_value_tied_within_group']+=sum(vals[j]==vals[ids[0]] for j in ids)>1
    body_counts=dict(distinct_raw_bodies=len(bodies),body_token_templates=len(families),
                     repeated_template_pairs=sum(v for v in families.values() if v>1),largest_template=max(families.values()),
                     distinct_ordered_intent_width_masks=len(actions))
    result=dict(seed=seed,draws=14400,pairs=len(parent_ids),domains=domains,numeral_width=amounts,
                candidate_count=widths,eligible_counts=role_widths,intent=intent,
                physical_count_pair_sizes=sizes,position_receipts=presentations,receipts=receipts,
                token_range=[min(token_width),max(token_width)],unique_raw_prompts=len(prompts),
                family_proxies=body_counts,schedule_sha256=digest.hexdigest(),
                scope='600 x 24 exact V101 TRAIN data schedule dry run; V99-derived; no model or held corpus',
                shortcut='Exact alias matching reproduces every mask without numeric or latent semantics. Same-body pairs refute a single query-blind mask or answer on both; project cannot infer unseen macrofamilies or contamination from normalized text uniqueness alone.')
    return (result,(prompts,bodies,set(families),set(actions),set(domains))) if include_internal_sets else result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    first, second=[summarize(s,include_internal_sets=True) for s in (37,83)]
    labels=('exact_raw_prompts','exact_raw_bodies','digit_masked_body_templates','intent_width_mask_geometry','domains')
    overlap={k:len(x&y) for k,x,y in zip(labels,first[1],second[1],strict=True)}
    a.out.write_text(json.dumps(dict(seeds=[first[0],second[0]],cross_seed_train_overlap=overlap),sort_keys=True,indent=2)+'\n')
