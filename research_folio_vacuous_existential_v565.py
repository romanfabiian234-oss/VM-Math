"""Why an existential inside an implication can pass an irrelevant-answer audit."""
import argparse,itertools,json
from collections import Counter
from pathlib import Path
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID,content,scope,facts

def rule(d,A,C,B,strong):
    test=all if strong else any
    return all(test((x,y) not in B or y not in C or x in A for y in d) for x in d)

def explicit(d,A,C,B):
    return all(x in A for x,y in B if y in C)
def sets(n):
    for bits in range(1<<n):yield {i for i in range(n) if bits>>i&1}
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    content(a.source,VALID);R=[]
    for row in map(json.loads,a.source.read_text().splitlines()):
        if any(scope(x)['mixed_adjacent'] and scope(x)['arity']>=2 for x in [*row['premises-FOL'],row['conclusion-FOL']]):R.append(row)
    assert len(R)==3 and len({facts(r) for r in R})==1
    # Private release shape only. Verify a relative statement under the exact formula shape.
    x=R[0]['premises-FOL'][1]
    assert x.startswith('∀x ∃y') and 'BornIn(x, y)' in x and '→ IsAmerican(x)' in x
    # Lift source proof skeleton into own de-identified constants.
    main=0;book=1;pod=2;city=3;outsider=4;spare=5
    d=range(6);A={main,city};C={city};B={(outsider,city)}
    assert rule(d,A,C,B,False) and not rule(d,A,C,B,True)
    assert any(y not in C for y in d) # one irrelevant witness works for all individuals
    assert rule(d,A,C,set(),True)
    # The actual query family never asks about a forced implication on outsider.
    # For the uncertain relational query, both truth signs have exact models
    # even after the stronger reading because the main subject already has A.
    base={'book':{book},'pod':{pod},'author':{(book,main)},'writes':{main}}
    assert all(q not in base['book'] for q in base['pod'])
    assert all(y in base['writes'] for x,y in base['author'] if x in base['book'])
    for extra in (set(),{(main,city)}):
        assert rule(d,A,C,extra,True) and rule(d,A,C,extra,False)
    Q=Counter()
    for n in (1,2,3):
        d=tuple(range(n));E=list(itertools.product(d,repeat=2))
        for A,C,mask in itertools.product(sets(n),sets(n),range(1<<(n*n))):
            B={e for i,e in enumerate(E) if mask>>i&1}
            w=rule(d,A,C,B,False);s=rule(d,A,C,B,True)
            assert s==explicit(d,A,C,B) and (not s or w)
            Q['finite_structures']+=1;Q['weak_true_strong_false']+=w and not s
            Q['weak_true_with_no_matching_antecedent_for_any_subject']+=w and not any(y in C for x,y in B)
    atomic(a.out,dict(route='vacuous_existential_scope_counterwitness',numeric=Q,
      corpus=dict(mixed_relational_rows_checked=3,independent_story_roots=1,
                  query_outcomes_unchanged_after_scope_repair=True,
                  source_rule_allows_witness_irrelevant_to_antecedent=True),
      notes='For the entailed and refuted query, symbolic Horn reasoning uses independent premises. For the undecided query, separate finite models witness both values even after scope repair. The formal grounding mismatch is genuine even though answer-only scoring cannot detect it here. No source prose or individual keys exported.'))
if __name__=='__main__':main()
