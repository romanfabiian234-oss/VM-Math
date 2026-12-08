"""TRAIN-only V99 binding diagnostics; eligibility heuristics see no amount values."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from vm_text_digit_selection_data_v99 import batch

TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]")
STOP={'a','an','the','for','of','in','from','and','to','it','its','as','which','had','at','is','what','only','by','with','was'}
NUM=re.compile(r'[0-9]+')


def words(tokens):
    return {x for x in tokens if x.isalpha() and x not in STOP}


def select(values, mask, intent):
    eligible=[i for i,m in enumerate(mask) if m]
    return min(eligible,key=lambda i:(values[i]*(-1 if intent else 1),i),default=None)


def summarize(results, method, selected, row):
    m=results[method]
    gold=row['eligible']
    m['exact_mask']+=list(selected)==gold
    m['correct_candidate_labels']+=sum(a==b for a,b in zip(selected,gold,strict=True))
    m['true_positive']+=sum(a and b for a,b in zip(selected,gold,strict=True))
    m['true_negative']+=sum(not a and not b for a,b in zip(selected,gold,strict=True))
    m['never_selects_a_candidate']+=not any(selected)
    m['eligible_total']+=sum(gold)
    m['foil_total']+=len(gold)-sum(gold)
    m['correct_selection_using_oracle_intent_and_amounts']+=select(row['values'],selected,row['intent'])==row['answer_index']


def audit(seed,n_batches=24,n=96):
    rows=[(step%6,row) for step in range(n_batches) for row in batch(seed,step,n)]
    out=defaultdict(Counter); receipts=Counter()
    for fold in range(6):
        role_prior=defaultdict(Counter)
        earlier=[]
        for f,r in rows:
            if f!=fold:
                w=len(r['eligible'])
                for i,gold in enumerate(r['eligible']):
                    role_prior[w,i][gold]+=1
            else:
                earlier.append(r)
        for r in earlier:
            raw=r['prompt'].lower()
            q1=raw.rsplit('. ',1)[1]
            body=raw.rsplit('. ',1)[0]
            clauses=raw.split('. ')
            qwords=words(TOKEN.findall(q1))
            clauses=[s for s in clauses if NUM.search(s)]
            if len(clauses)!=len(r['eligible']) or NUM.search(q1):
                raise ValueError('expected one amount per record and zero in query')
            group=r['group'].lower()
            assert group in q1
            exact_alias=[group in s for s in clauses]
            summarize(out,'explicit_group_from_generator_metadata_oracle',exact_alias,r)
            for s,gold in zip(clauses,r['eligible'],strict=True):
                receipts['eligible_exact_group' if gold else 'foil_exact_group']+=group in s
                receipts['eligible_any_group_word' if gold else 'foil_any_group_word']+=bool(set(group.split())&words(TOKEN.findall(s)))
                receipts['eligible_total' if gold else 'foil_total']+=1
            masks={'width_position_only':[(role_prior[len(clauses),i][True]>=role_prior[len(clauses),i][False])
                                          for i in range(len(clauses))]}
            record_words=[words(TOKEN.findall(s)) for s in clauses]
            full_scores=[len(qwords&w) for w in record_words]
            # Discard prompt-general token overlap when all measured records contain it.
            discriminative=qwords&set.union(*record_words)-set.intersection(*record_words)
            d_scores=[len(discriminative&w) for w in record_words]
            masks['whole_record_query_nonuniversal_word_max']=[v==max(d_scores) for v in d_scores]
            # The raw adjacent bigram preserves the complete stable group alias
            # without invoking the generator metadata or seeing numeric values.
            def adjacent(text):
                ts=TOKEN.findall(text)
                return {(a,b) for a,b in zip(ts,ts[1:]) if a.isalpha() and b.isalpha() and a not in STOP and b not in STOP}
            q_bigrams=adjacent(q1)
            bigram_scores=[len(adjacent(s)&q_bigrams) for s in clauses]
            masks['whole_record_query_bigram_max']=[v==max(bigram_scores) for v in bigram_scores]
            masks['whole_record_query_word_max']=[v==max(full_scores) for v in full_scores]
            tokens=TOKEN.findall(body)
            nums=[i for i,t in enumerate(tokens) if NUM.fullmatch(t)]
            for radius in (3,5,8):
                scores=[len(qwords&words(tokens[max(0,i-radius):i]+tokens[i+1:i+radius+1])) for i in nums]
                masks[f'raw_pm{radius}_query_word_max']=[v==max(scores) for v in scores]
            for name,mask in masks.items():
                summarize(out,name,mask,r)
            receipts['records_uniform_query_overlap']+=len(set(full_scores))==1
            receipts['layout_first_candidate_eligible']+=r['eligible'][0]
            receipts['layout_last_candidate_eligible']+=r['eligible'][-1]
    return dict(seed=seed,scope='original_V99_TRAIN_synthetic_only',rows=len(rows),
                receipts=receipts,methods=out,
                note='No amount enters eligibility heuristics. End-to-end column separately adds exact oracle values and intent after the predicted mask; not a learned or held score. Metadata alias is an oracle visibility check, generic overlap is raw. Position prior trained as simple observed counts on five distinct batch blocks; no transformer fit.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps([audit(s) for s in (37,83)],sort_keys=True,indent=2)+'\n')
