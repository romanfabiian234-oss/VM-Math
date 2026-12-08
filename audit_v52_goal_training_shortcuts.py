"""TRAIN-only descriptive shortcuts for V51 same-body generated goal pairs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from vm_same_body_goal_pair_data_v51 import training_rows

WORD=re.compile(r"[a-z]+(?:['’][a-z]+)?",re.I)
DIGIT=re.compile(r'[0-9]+')
HEADER=re.compile(r'\bThe ([^.!?]+?) and the ([^.!?]+?) are alternative outcomes; only the chosen route runs\.',re.I)


def _words(s):
    return [w.casefold() for w in WORD.findall(s)]


def _alias_pattern(alias):
    return re.compile(r'(?<![A-Za-z])'+re.escape(alias)+r'(?![A-Za-z])',re.I)


def _records(rows):
    for r in rows:
        body,q=r['body'],r['question']
        m=HEADER.search(body)
        assert m
        aliases=[m[1],m[2]]
        patterns=[_alias_pattern(k) for k in aliases]
        sols=[i for i,p in enumerate(patterns) if p.search(q)]
        assert len(sols)==1
        branch=sols[0]
        sentences=[(part.start(),part.end(),part.group().strip())
                   for part in re.finditer(r'[^.]+(?:\.|$)',body)]
        paths=[[] for _ in aliases]
        for left,right,line in sentences:
            for i,p in enumerate(patterns):
                if re.search(r'\bif the '+re.escape(aliases[i])+r'(?![A-Za-z])',line,re.I):
                    paths[i].append((left,right,line))
        assert all(paths)
        query_words=set(_words(q))
        masked_q=' '.join(_words(patterns[branch].sub(' goalalias ',q)))
        aliasfree=set(_words(patterns[branch].sub(' ',q)))
        def evidence(i,remove):
            text=' '.join(s for _,_,s in paths[i])
            if remove:
                text=patterns[i].sub(' ',text)
            return set(_words(text))
        hits=[len(query_words&evidence(i,False)) for i in (branch,1-branch)]
        masked_hits=[len(aliasfree&evidence(i,True)) for i in (branch,1-branch)]
        digits=list(DIGIT.finditer(body))
        nums=[int(n.group()) for n in digits]
        assert len(nums) in (4,5) and nums==[int(n.group()) for n in DIGIT.finditer(r['text'])]
        i,o,j,t,k=r['plan']
        target=digits[k].start()
        target_roles=[side for side,path in enumerate(paths) if any(left<=target<right for left,right,_ in path)]
        role='own_clause' if target_roles==[branch] else 'other_clause' if target_roles else 'shared_or_outside'
        assert len(target_roles)<=1
        yield {'parent':r['parent'],'id':r['id'],'branch_index':branch,
               'branch_alias':aliases[branch].casefold(),'query_frame':masked_q,
               'query_end_last3':' '.join(_words(q)[-3:]),'second_pointer':k,
               'scope':role,'question_clause_overlap':hits,'no_alias_overlap':masked_hits,
               'first_initial':i,'first_operand':j,'first_op':o,'second_op':t,
               'second_value_rank_ascending':sorted(nums).index(nums[k]),
               'second_is_smallest':nums[k]==min(nums),'second_is_largest':nums[k]==max(nums),
               'count':len(nums),'pointer2_is_last_physical':k==len(nums)-1,'family':r['family']}


def _distribution(records,field):
    groups=defaultdict(Counter)
    for r in records:
        groups[r[field]][r['second_pointer']]+=1
    return {str(key):dict(sorted(hist.items())) for key,hist in sorted(groups.items())}


def _mode_upper(records,*fields):
    grouped=defaultdict(Counter)
    for r in records:
        grouped[tuple(r[k] for k in fields)][r['second_pointer']]+=1
    return {'groups':len(grouped),'best_in_sample_hits':sum(max(h.values()) for h in grouped.values())}


def _summarize(rows):
    metrics=list(_records(rows)); n=len(metrics)
    groups=defaultdict(list)
    for r in metrics:groups[r['parent']].append(r)
    assert all(len(g)==2 and g[0]['query_frame']==g[1]['query_frame'] for g in groups.values())
    assert len(groups)*2==n
    changed_pointer=sum(a['second_pointer']!=b['second_pointer'] for a,b in groups.values())
    changed_op=sum(a['second_op']!=b['second_op'] for a,b in groups.values())
    lexical={}
    for name in ('question_clause_overlap','no_alias_overlap'):
        score=Counter('own_wins' if r[name][0]>r[name][1] else 'wrong_wins' if r[name][0]<r[name][1] else 'tie' for r in metrics)
        score['own_total_shared_word_types']=sum(r[name][0] for r in metrics)
        score['other_total_shared_word_types']=sum(r[name][1] for r in metrics)
        lexical[name]=dict(score)
    return {
        'rows':n,'parents':len(groups),'body_only_ceiling_for_exact_full_plan_hits':len(groups),
        'body_only_ceiling_for_second_pointer_hits':n-changed_pointer,
        'parents_with_changed_second_pointer':changed_pointer,
        'parents_with_changed_second_operation':changed_op,
        'position':{k:_distribution(metrics,k) for k in ('query_frame','query_end_last3','branch_alias','branch_index','family','count')},
        'best_in_sample_majority_hits':{
            'global_ordinal':_mode_upper(metrics),
            'number_count':_mode_upper(metrics,'count'),
            'query_frame_alias_removed':_mode_upper(metrics,'query_frame'),
            'query_end_last3':_mode_upper(metrics,'query_end_last3'),
            'branch_alias':_mode_upper(metrics,'branch_alias'),
            'branch_choice_index':_mode_upper(metrics,'branch_index'),
            'count_and_branch_choice_index':_mode_upper(metrics,'count','branch_index'),
        },
        'lexical_query_overlap_vs_branch_clauses':lexical,
        'designated_pointer_sentence':dict(Counter(r['scope'] for r in metrics)),
        'second_value_rank_ascending':dict(Counter(r['second_value_rank_ascending'] for r in metrics)),
        'numeric_baseline_exact_hits':{k:sum(bool(r[k]) for r in metrics)
                                      for k in ('second_is_smallest','second_is_largest','pointer2_is_last_physical')},
        'ordered_first_subtraction_printing':dict(Counter('initial_after_debit' if r['first_initial']>r['first_operand'] else 'initial_before_debit'
                                                    for r in metrics if r['first_op']=='-')),
        'training_text_sha256':sha256(json.dumps(sorted(r['text'] for r in rows),
                                            ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
    }


def audit(seeds=(37,83),parents=216):
    start=process_time()
    return {'scope':'V51 original synthetic TRAIN only; descriptive, no model or predictions',
            'results':{str(seed):_summarize(training_rows(seed,parents)) for seed in seeds},
            'limitations':['Majority counts are fitted on the same generated examples; they are descriptive upper bounds, not held accuracy.',
                           'Literal lexical overlap is not semantic evidence of the correct plan.',
                           'Generated branch-clause patterns are parsed only offline for diagnosis; no inference rule.',
                           'Same-body full-plan ceiling follows distinct verified plans per pair; same-pointer pairs may still need the query to choose the second operation.'],
            'prospective_controls':['Predeclare counterbalanced exact branch-clause reorderings and semantically consistent relabeling.',
                                    'Check branch aliases and query endings remain balanced against pointer targets in each numeric-count stratum.',
                                    'Do not tune phrasing against held examples or change these original rows.'],
            'cpu_seconds':process_time()-start}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,action='append')
    p.add_argument('--parents',type=int,default=216)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.seed or (37,83),a.parents),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
