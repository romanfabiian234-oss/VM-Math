"""TRAIN-only synthetic V61 audit: grouped shortcut baselines, no model."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from vm_paired_final_goal_data_v61 import training_rows

DIGIT=re.compile(r'[0-9]+')
WORD=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
BRANCH=re.compile(r'\bIf handling the ([^,.]+),([^.]*)\.',re.I)
QUERY=re.compile(r'^(?:For the (?P<for>[^,]+),|If the (?P<if>.+?) is chosen,)',re.I)


def _words(s):
    return tuple(w.casefold() for w in WORD.findall(s))


def _bigrams(s):
    flat=' '.join(_words(s))
    return {flat[i:i+2] for i in range(len(flat)-1)}


def _jaccard(a,b):
    u=a|b
    return Fraction(len(a&b),len(u)) if u else Fraction(0)


def _unique_top(scored):
    best=max(v for _,v in scored)
    winners=[i for i,v in scored if v==best]
    return winners[0] if len(winners)==1 else None


def _extract(row):
    body=row['body']; q=row['question']
    digits=list(DIGIT.finditer(body)); by_start={m.start():i for i,m in enumerate(digits)}
    clauses=[]
    for m in BRANCH.finditer(body):
        number=list(DIGIT.finditer(m[2]))
        assert len(number)==1 and m.start(2)+number[0].start() in by_start
        clauses.append((by_start[m.start(2)+number[0].start()],m[1],m.group()))
    m=QUERY.match(q)
    assert m and len(clauses)==2
    frame=m.lastgroup
    alias=m[frame]
    assert row['final_number_index'] in [c[0] for c in clauses]
    assert len(digits) in (4,5)
    return dict(parent=row['parent'],family=row['family'],branch_clauses=clauses,frame=frame,alias=alias,
                raw_question=q,raw_body=body,safe_width=len(digits),label=row['final_number_index'],
                op=row['operation'],pairs_signature=[c[0] for c in clauses])


def _lexical_heuristics(r):
    alias=set(_words(r['alias']))
    q=set(_words(r['raw_question']))
    alias_grams=_bigrams(r['alias']); question_grams=_bigrams(r['raw_question'])
    return {
        'alias_exact_word_overlap':_unique_top([(i,len(alias&set(_words(ref)))) for i,ref,_ in r['branch_clauses']]),
        'query_exact_word_overlap':_unique_top([(i,len(q&set(_words(clause)))) for i,_,clause in r['branch_clauses']]),
        'alias_character_bigram_jaccard':_unique_top([(i,_jaccard(alias_grams,_bigrams(ref))) for i,ref,_ in r['branch_clauses']]),
        'query_character_bigram_jaccard':_unique_top([(i,_jaccard(question_grams,_bigrams(clause))) for i,_,clause in r['branch_clauses']]),
    }


def _ties_low(hist):
    return min(hist,key=lambda k:(-hist[k],k)) if hist else None


def _majorities(train):
    width=defaultdict(Counter); alias=defaultdict(Counter); exact=defaultdict(Counter)
    branch=defaultdict(Counter); frame=defaultdict(Counter)
    for r in train:
        w=r['safe_width']; key=r['alias']
        width[w][r['label']]+=1
        alias[key,w][r['label']]+=1
        exact[r['raw_question'],w][r['label']]+=1
        frame[r['frame'],w][r['label']]+=1
        branch[key][r['pairs_signature'].index(r['label'])]+=1
    def guess(r):
        w=r['safe_width']; a=r['alias'];b=r['pairs_signature']
        p=_ties_low(width.get(w,{})); this=_ties_low(branch.get(a,{}))
        return {
          'width_ordinal':p,
          'alias_width_exact_lookup':_ties_low(alias.get((a,w),{})),
          'question_width_exact_lookup':_ties_low(exact.get((r['raw_question'],w),{})),
          'query_frame_width':_ties_low(frame.get((r['frame'],w),{})),
          'alias_body_clause_order_lookup':b[this] if this is not None else None,
        }
    return guess


def _measure(items):
    grouped=defaultdict(list); c=Counter()
    for r,p in items:
        match=p==r['label']; c['rows']+=1; c['hits']+=match
        c['abstains']+=p is None
        grouped[r['parent']].append((match,p is None))
    assert all(len(g)==2 for g in grouped.values())
    c['parents']=len(grouped)
    c['both_goals_correct']=sum(all(v[0] for v in g) for g in grouped.values())
    c['both_goals_answered']=sum(not any(v[1] for v in g) for g in grouped.values())
    return dict(c)


def _split_eval(train,test):
    assert train and test and not {r['parent'] for r in train}&{r['parent'] for r in test}
    guess=_majorities(train)
    sims=[dict(guess(r),**_lexical_heuristics(r)) for r in test]
    vocabulary={w for r in train for w in _words(r['alias'])}
    aliases={r['alias'] for r in train}
    return {
        'fit_parent_count':len({r['parent'] for r in train}),
        'test_parent_count':len({r['parent'] for r in test}),
        'exact_test_alias_known_rows':sum(r['alias'] in aliases for r in test),
        'all_alias_words_in_fit_vocabulary_rows':sum(set(_words(r['alias']))<=vocabulary for r in test),
        'test_rows':len(test),
        'baselines':{key:_measure([(r,h[key]) for r,h in zip(test,sims,strict=True)]) for key in sims[0]},
    }


def _audit(seed,parents):
    rows=[_extract(r) for r in training_rows(seed,parents)]
    source_groups=defaultdict(list)
    for r in rows:
        source_groups[r['parent']].append(r)
    assert all(len(g)==2 for g in source_groups.values())
    assert all(a['family']==b['family'] and a['frame']==b['frame'] and a['op']==b['op']
               for a,b in source_groups.values())
    testids={g for g in source_groups if int(sha256(('v63-parent-fold/'+g).encode()).hexdigest()[:8],16)%5==0}
    family_counts=defaultdict(Counter)
    for r in rows:
        family_counts[r['family']][r['op']]+=1
    digest=sha256(json.dumps(sorted((r['parent'],r['label'],r['family']) for r in rows),
                             ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    return {
       'parents':parents,'rows':len(rows),'paired_label_geometry_sha256':digest,
       'family_operation_histogram':{f:dict(c) for f,c in sorted(family_counts.items())},
       'family_only_operation_oracle_in_sample_hits':sum(max(h.values()) for h in family_counts.values()),
       'matched_parent_fold':_split_eval([r for r in rows if r['parent'] not in testids],
                                         [r for r in rows if r['parent'] in testids]),
       'leave_alias_family_out':{family:_split_eval([r for r in rows if r['family']!=family],
                                                  [r for r in rows if r['family']==family])
                                for family in sorted(family_counts)},
       'leave_query_frame_out':{frame:_split_eval([r for r in rows if r['frame']!=frame],
                                                 [r for r in rows if r['frame']==frame])
                                for frame in sorted({r['frame'] for r in rows})},
       'all_rows_label_free_overlap':{key:_measure([(r,_lexical_heuristics(r)[key]) for r in rows])
                                     for key in _lexical_heuristics(rows[0])},
    }


def audit(seeds=(37,83),parents=216):
    begin=process_time()
    result={str(seed):_audit(seed,parents) for seed in seeds}
    return {
      'scope':'Original synthetic V61 TRAIN generator only. All splits keep entire outcome pairs.',
      'results':result,
      'limits':['Majority lookup is a descriptive non-neural shortcut; no hand-written cross-synonym map.',
                'Alias-only bigrams use the raw authored clause/goal frame parser to isolate text spans; stronger than unrestricted raw similarity.',
                'Repeated alias/frame vocabulary can favor the paired parent split, so report separate leave-family and leave-frame feasibility.',
                'The known branch family determines the final op in the generator, not which sibling target is requested. Not evidence of general semantic transfer.',
                'No trained model, shape changes, held data, or raw publication.'],
      'cpu_seconds':process_time()-begin,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,action='append')
    p.add_argument('--parents',type=int,default=216)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.seed or (37,83),a.parents),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
