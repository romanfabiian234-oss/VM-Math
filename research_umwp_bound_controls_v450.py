"""Human-reviewed naturally occurring controls for a bound-keyword refusal rule."""
import argparse,json
from fractions import Fraction as F
from itertools import count
from pathlib import Path
from research_umwp_answerability_v446 import SHA,words,positions
from research_umwp_author_witness_v448 import data
from experiment_queue import atomic

def unique(candidates):
    a=list(candidates)
    assert len(a)==1
    return a[0]

def main():
    p=argparse.ArgumentParser()
    for k in ('source','witness','gsm','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    src={r['id']:r for r in data(a.source,SHA,True)}
    neg=json.loads(Path(a.witness).read_text())['records']
    gx=json.loads(Path(a.gsm).read_text())['witnesses']
    assert len(neg)==9 and len(gx)==1
    # Human review set: units, requested quantity, and exact conditions used,
    # with independent finite checks for optima and simple affine relations.
    answers={
        386:('inactive_capacity_bound',unique(k for k in range(37) if k==12+4)),
        1188:('maximum_under_capacity',max(k for k in range(201) if k+30*2*2<=200)),
        1479:('exact_relative_arithmetic',unique(k for k in range(50001) if k+(4*k+1000)==50000)),
        1676:('exact_relative_arithmetic',unique(7+4*k for k in range(53) if k+(7+4*k)==52)),
        1684:('minimum_under_threshold',next(k for k in count() if 600+k>=8*200)),
        2194:('minimum_under_threshold',next(k for k in count() if 6*12+22+k>=10*12+6)),
        2200:('difference_of_nested_sets',unique(a-b for a in range(121) for b in range(a+1) if 100*a==85*120 and 100*b==60*120)),
        2274:('constant_age_gap',4*8+3-8),
        2450:('exact_relative_arithmetic',unique(k+20 for k in range(151) if 10*k-40==20+10*30)),
    }
    out=[]
    for idx,(why,k) in sorted(answers.items()):
        r=src[idx]
        assert r['answerable'] and F(str(r['answer'][0]))==k and list(positions(words(r['question'])))
        out.append(dict(id=idx,type=why,answer=k))
    nr=[r['id'] for r in neg]+[r['edited_id'] for r in gx]
    assert not set(nr)&set(answers) and len(nr)==len(set(nr))
    assert all(not src[i]['answerable'] and list(positions(words(src[i]['question']))) for i in nr)
    # Conditional witness, rather than assuming that the stated minimum is realized.
    k=2036;r=src[k];assert r['answerable'] and F(str(r['answer'][0]))==14400
    possible=[12*(m+2*m) for m in (400,401)];assert possible==[14400,14436]
    atomic(Path(a.out),dict(route='bound_keyword_false_refusal',reviewed_exact_controls=out,
        checked_underdetermined=len(nr),baseline=dict(true_refusals=len(nr),false_refusals=len(out),
        deferred_author_label=dict(id=k,answers_if_alternating_at_actual_base=possible)),
        limitation='Purposeful selection with independent human interpretation, not a population estimate or a text parser. Raw questions are not published.'))
if __name__=='__main__':main()
