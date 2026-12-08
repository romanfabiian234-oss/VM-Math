"""V79 TRAIN-only amount detachment, lexical markers, and extrema probe."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

from vm_gsm8k_grounded_dag_v79 import TOKEN, SOURCE_PATH, apply, training_rows

MARKERS={
    'superlative': r'\b(?:most|least|fewest|largest|smallest|greatest|lowest|highest|biggest|minimum|maximum)\b',
    'comparative': r'\b(?:larger|smaller|bigger|greater|lower|higher|heavier|lighter|fewer|closer|farther|further)\b',
    'more_less_than': r'\b(?:more|less)\s+than\b',
    'constraint':r'\b(?:at\s+least|at\s+most|no\s+more\s+than|no\s+less\s+than)\b',
    'difference':r'\b(?:difference|how\s+(?:many|much)\s+(?:more|less|fewer))\b',
}


def cyclic_detach(values, story):
    if len(values)<2:
        return tuple(values)
    seed=int.from_bytes(sha256(story.encode("utf-8")).digest()[:8],"big")
    for shift in range(len(values)-1):
        k=1+(seed+shift)%(len(values)-1)
        rotated=values[k:]+values[:k]
        if rotated!=values:return rotated
    return values


def rank_tuple(values,refs,op):
    order={i:k for k,i in enumerate(sorted(range(len(values)),key=lambda j:(values[j],j)))}
    pair=tuple(order[i] for i in refs)
    return tuple(sorted(pair)) if op in '+*' else pair


def replay(path,values):
    trace=[]
    for n in path:
        a,b=((values if kind=='raw' else trace)[i] for kind,i in (n['left'],n['right']))
        trace.append(apply(a,n['op'],b))
    return tuple(trace)


def numeric_probe(examples):
    result=defaultdict(Counter)
    for fold in range(6):
        grouped={space:defaultdict(Counter) for space in ('physical','amount_rank')}
        for f,op,width,first,byv in examples:
            if f==fold:continue
            grouped['physical'][op,width][first]+=1
            grouped['amount_rank'][op,width][byv]+=1
        for f,op,w,first,byv in examples:
            if f!=fold:continue
            pairs={tuple(sorted(p)) if op in '+*' else p for p in product(range(w),repeat=2)}
            for space,answer in (('physical',first),('amount_rank',byv)):
                bank=grouped[space][op,w]
                y=min(pairs,key=lambda p:(-bank[p],p))
                result[space]['correct']+=y==answer
                result[space]['rows']+=1
                result[space]['distinct_extrema_predicted']+=y in {(0,w-1),(w-1,0)}
                result[space]['same_ref_predicted']+=y[0]==y[1]
    return dict(result)


def audit(source=SOURCE_PATH):
    records=training_rows(source,127,False)
    counts=Counter()
    lexical=defaultdict(Counter)
    width=Counter()
    values_seen=Counter()
    first_zero=Counter()
    extrema=Counter()
    examples=[]
    for row in records:
        text=row['prompt']; tokens=TOKEN.findall(text.lower())
        q0=1+max((i for i,t in enumerate(tokens[:-1]) if t in ('.','?','!')),default=-1)
        query=' '.join(tokens[q0:])
        raw=tuple(int(text[a:b]) for a,b in row['numeric_char_spans'])
        detached=cyclic_detach(raw," ".join(tokens[:q0] if q0 else tokens))
        assert sorted(raw)==sorted(detached) and all(0<=x<=127 for x in raw)
        raw_trace=replay(row['path'],raw)
        assert list(raw_trace)==row['trace'] and all(0<=x<=127 for x in raw_trace)
        fake_trace=replay(row['path'],detached)
        width[len(raw)]+=1
        values_seen.update(raw)
        counts['raw_number_occurrences']+=len(raw)
        counts['stories_with_duplicate_values']+=len(raw)!=len(set(raw))
        counts['changed_detached_values']+=sum(a!=b for a,b in zip(raw,detached,strict=True))
        counts['distinct_used_positions']+=len(row['provenance']['used_raw'])
        counts['changed_used_positions']+=sum(raw[i]!=detached[i] for i in row['provenance']['used_raw'])
        counts['detached_true_trace_changed']+=fake_trace!=raw_trace
        counts['detached_true_trace_outside_0_127']+=any(not 0<=x<=127 for x in fake_trace)
        counts['detached_true_final_changed']+=fake_trace[-1]!=raw_trace[-1]
        for k,p in MARKERS.items():
            lexical['full'][k]+=bool(re.search(p,text.lower()))
            lexical['last_question_or_text_if_no_final_boundary'][k]+=bool(re.search(p,query))
        counts['full_any_lexical_marker']+=any(re.search(p,text.lower()) for p in MARKERS.values())
        counts['query_any_lexical_marker']+=any(re.search(p,query) for p in MARKERS.values())
        n=row['path'][0]
        refs=(n['left'][1],n['right'][1]); op=n['op']
        assert n['left'][0]==n['right'][0]=='raw'
        r=rank_tuple(raw,refs,op)
        extrema[f'{op}:both_distinct_extrema']+=set(r)=={0,len(raw)-1}
        extrema[f'{op}:any_extremum']+=bool(set(r)&{0,len(raw)-1})
        extrema[f'{op}:same_ref']+=refs[0]==refs[1]
        extrema[f'{op}:all_first']+=1
        if any(re.search(p,query) for p in MARKERS.values()):
            first_zero['marker_query_count']+=1
            first_zero['marker_query_both_extrema']+=set(r)=={0,len(raw)-1}
        norm=' '.join(TOKEN.findall(re.sub(r'[0-9]+','N',text.lower())))
        fold=int.from_bytes(sha256(norm.encode()).digest()[:8],'big')%6
        examples.append((fold,op,len(raw),tuple(sorted(refs)) if op in '+*' else refs,r))
    return dict(scope='pinned_V79_TRAIN_only',stories=len(records),candidate_counts=width,
                raw_value_multiset_histogram=values_seen,counts=counts,marker_counts=lexical,
                extrema_first_step=extrema,query_marked_subset=first_zero,
                diagnostic_six_fold_with_gold_op_and_width=numeric_probe(examples),
                note='Lexical marker counts establish surface words only, not that the semantic choice depends on numeric magnitude. Control mirrors V96 final-question-stripped body SHA shifted rotation. Detached annotations are unchanged physical references; replays are diagnostics and not replacement truth. Full/last question is punctuation segmented, not semantic parsing.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=SOURCE_PATH)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args()
    opts.out.write_text(json.dumps(audit(opts.source),sort_keys=True,indent=2)+'\n')
