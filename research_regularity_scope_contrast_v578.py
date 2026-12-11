"""Balanced theorem-target distinctions prior to any language-model fit."""
import argparse,itertools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from research_chirp_property_scope_v576 import classify
from research_rational_uniform_domain_v574 import classify as classify_rational
from research_weighted_cantor_scope_v577 import holder_at

KEYS=('continuous','uniform','diff_at_zero','C1','absolute_continuity','bounded_variation','lipschitz')
def chirp(a,b):
    z=classify(F(a),F(b))
    return (z['continuous'],z['continuous'],z['differentiable_at_zero'],z['continuous_derivative'],
            z['absolutely_continuous'],z['bounded_variation'],z['lipschitz'])
def own_profiles():
    # Independent transparent proof obligations retained with the type, not prompt wording.
    rows=[('chirp','compact',chirp(a,1)) for a in ['1/2','3/2','2','5/2']]
    rows+= [
     ('cusp','compact',(1,1,0,0,1,1,1)),     # |x|: reverse triangle inequality, different slopes.
     ('radical','compact',(1,1,0,0,1,1,0)),  # sqrt: integrable derivative representation; steep at zero.
     ('cantor','compact',(1,1,0,0,0,1,0)),   # weighted Cantor left branch weight 1/2 > contraction.
     ('step','compact',(0,0,0,0,0,1,0)),     # jump at zero, one monotone increment.
     ('square','unbounded',(1,0,1,1,0,0,0)), # global uniform/AC fails; tail variation grows.
     ('square','compact',(1,1,1,1,1,1,1)),
     ('affine','unbounded',(1,1,1,1,1,0,1)), # globally AC by total length bound; unbounded variation.
    ]
    assert classify_rational([0,0,1],[1],None,None,False,False)=='superlinear_tail'
    assert classify_rational([0,0,1],[1],F(-2),F(2),True,True)=='uniform_and_lipschitz'
    assert holder_at(F(1,3),F(1,2),F(3,5)) and not holder_at(F(1,3),F(1,2),F(1))
    return [(n,d,tuple(map(bool,p))) for n,d,p in rows]
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=own_profiles();cross=[];counts=Counter();must_read=0
    for i,j in itertools.combinations(range(len(KEYS)),2):
        positive=[k for k,(_,_,r) in enumerate(rows) if r[i] and not r[j]]
        negative=[k for k,(_,_,r) in enumerate(rows) if r[j] and not r[i]]
        equal=[k for k,(_,_,r) in enumerate(rows) if r[j]==r[i]]
        assert positive or negative
        must_read+=len(positive)+len(negative)
        cross.append(dict(a=KEYS[i],b=KEYS[j],only_a=len(positive),only_b=len(negative),same_answer=len(equal),
                          domains=sorted({rows[k][1] for k in positive+negative})))
    for nam,d,pane in rows:
        C,U,D,C1,A,B,L=pane
        assert C>=U>=A>=L and D>=C1
        assert d!='compact' or B>=A
        counts['nonconstant_target_group']+=len(set(pane))>1
    atomic(a.out,dict(route='proof_scoped_regularity_contrast_matrix',properties=len(KEYS),profiles=len(rows),
       independent_mechanism_families=len({k for k,d,p in rows}),pair_profiles_where_target_changes_truth=must_read,
       all_property_pairs_separated=True,groups=counts,contrast=cross,
       limits='Quantified over original interval domain, including global absolute continuity on R where noted. Eleven checked profiles from seven distinct analytic mechanisms; no source prose, no neural benchmark, no train or next-run fixture substitution. A next language diagnostic must hold both analytic families and surface families, and keep analytic theorem selection separate from reading the requested predicate.'))
if __name__=='__main__':main()
