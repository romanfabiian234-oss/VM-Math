"""TRAIN-only ordered-reference dependence diagnostic for V79."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from math import log2
from pathlib import Path
import re

from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, training_rows

COMMUTATIVE={'+','*'}


def pair_key(refs, op):
    """Use physical occurrence IDs, not their displayed numeric values."""
    return tuple(sorted(refs)) if op in COMMUTATIVE else tuple(refs)


def pair_correctness(pred, gold, op):
    """Counts of aligned correct operand slots, best allowed order under gold op."""
    pred,gold=tuple(pred),tuple(gold)
    if len(pred)!=2 or len(gold)!=2:
        raise ValueError('expected two operation operands')
    direct=sum(a==b for a,b in zip(pred,gold,strict=True))
    if op in COMMUTATIVE:
        direct=max(direct,sum(a==b for a,b in zip(pred,gold[::-1],strict=True)))
    return direct


def groups(rows):
    events=[]
    for row in rows:
        canonical=' '.join(re.findall(r'[a-z]+|<n>',re.sub(r'[0-9]+','<n>',row['prompt'].lower())))
        fold=int.from_bytes(sha256(canonical.encode()).digest()[:8],'big')%6
        depth=len(row['path'])
        width=len(row['numeric_char_spans'])
        ep=[]
        for pos,n in enumerate(row['path']):
            p=n['left'],n['right']
            ep.append((pos,depth,width,n['op'],p))
        events.append((fold,ep))
    return events


def features(pos,depth,width,op):
    # Fine stratum and two explicit shared backoffs. Gold op/depth are
    # diagnostic conditions given to BOTH baselines, not inference features.
    return ((pos,depth,width,op),(pos,width,op),(pos,width))


def lexical_candidates(pos,width):
    return [('raw',i) for i in range(width)]+[('step',i) for i in range(pos)]


def predict(cohort, choices, op, joint):
    support=Counter(map(lambda p: pair_key(p,op),cohort))
    first=Counter(l for l,r in cohort)
    second=Counter(r for l,r in cohort)
    candidates=sorted({pair_key(p,op) for p in product(choices,repeat=2)})
    # Same physical inventory. Independent marginals have add-one smoothing;
    # for a commutative pair sum probability of both permissible orders.
    def mass(p):
        a,b=p
        if joint:
            return support[p]
        result=(first[a]+1)*(second[b]+1)
        if op in COMMUTATIVE and a!=b:
            result+=(first[b]+1)*(second[a]+1)
        return result
    return min(candidates,key=lambda p:(-mass(p),p))


def audit(source=SOURCE_PATH):
    rows=training_rows(source=source,limit=127,include_division=False)
    episodes=groups(rows)
    prevalence=Counter()
    reverse_order_counterpart=Counter()
    ordered_by_stratum=defaultdict(Counter)
    for _,ep in episodes:
        for pos,depth,width,op,(a,b) in ep:
            same='same' if a==b else 'different'
            prevalence[f'{pos+1}/{op}/{a[0]}/{b[0]}/{same}']+=1
            ordered_by_stratum[features(pos,depth,width,op)[0]][(a,b)]+=1
    for _,ep in episodes:
        for pos,depth,width,op,(a,b) in ep:
            if op in COMMUTATIVE and a!=b:
                reverse_order_counterpart['distinct_reference_commutative_rows']+=1
                if ordered_by_stratum[features(pos,depth,width,op)[0]][(b,a)]:
                    reverse_order_counterpart['both_authored_orders_seen_same_gold_stratum']+=1

    sums={k:Counter() for k in ('joint','independent')}
    selected_levels=Counter()
    for fold in range(6):
        bank=defaultdict(list)
        for f,ep in episodes:
            if f!=fold:
                for pos,depth,width,op,p in ep:
                    for k in features(pos,depth,width,op):
                        bank[k].append(p)
        for f,ep in episodes:
            if f!=fold: continue
            wins={'joint':True,'independent':True}
            for pos,depth,width,op,gold in ep:
                opts=lexical_candidates(pos,width)
                lev,train=next(((l,bank[k]) for l,k in enumerate(features(pos,depth,width,op))
                                if len(bank[k])>=4),(3,[]))
                selected_levels[lev]+=1
                for method in sums:
                    pred=predict(train,opts,op,joint=method=='joint')
                    num=pair_correctness(pred,gold,op)
                    wins[method]&=num==2
                    sums[method][f'all_{num}_slots_correct']+=1
                    sums[method][f'step{pos+1}_{num}_slots_correct']+=1
                    sums[method][f'op{op}_{num}_slots_correct']+=1
            for m,all_ok in wins.items():sums[m]['whole_document_all_pairs_correct']+=all_ok

    # Empirical plug-in MI: descriptive within matched strata, upward-biased
    # for small groups, doesn't independently establish generalization.
    weighted=total=0
    for pairs in ordered_by_stratum.values():
        left=Counter();right=Counter(); n=sum(pairs.values())
        for (a,b),count in pairs.items():
            left[a]+=count;right[b]+=count
        weight=sum(c*log2(c*n/(left[a]*right[b])) for (a,b),c in pairs.items())
        weighted+=weight;total+=n
    return dict(scope='pinned_V79_TRAIN_only',documents=len(rows),steps=total,
                prevalence=prevalence,commutative_order_census=reverse_order_counterpart,
                full_strata=len(ordered_by_stratum),doc_fold_backoff_level_counts=selected_levels,
                ordered_reference_empirical_conditional_mi_bits=weighted/total,
                matched_diagnostic=sums,
                protocol='Six-fold whole digit-masked normalized documents. Both baselines know gold op/depth during stratum selection, with shared sparse backoffs. No arithmetic or number values used. For model logits, freeze a common decoder/candidate mask; report 0/1/2 aligned operand hits and all pairs per document, plus swapped-exact commutative, ordered subtraction, exact opcode+pair, STOP, and per-step prior/raw strata. Do not let output equivalence depend on predicted wrong op.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),sort_keys=True,indent=2)+'\n')
