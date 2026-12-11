"""Do not answer the wrong regularity question for the same oscillating function."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
import mpmath as mp
from sympy import symbols,pi,cos,sin,simplify
from experiment_queue import atomic
from research_chirp_holder_scope_v575 import exponent

def classify(a,b):
    return dict(continuous=a>0,differentiable_at_zero=a>1,
        continuous_derivative=a>1+b,absolutely_continuous=a>b,
        bounded_variation=a>b,lipschitz=a>=1+b,sharp_holder=exponent(a,b))
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
    n=symbols('n',positive=True,integer=True)
    assert simplify(sin(2*pi*n))==0 and simplify(sin(pi+2*pi*n))==0
    assert simplify(cos(2*pi*n))==1 and simplify(cos(pi+2*pi*n))==-1
    g=Random(576);C=Counter();mp.mp.dps=65
    P=[(F(1),F(1)),(F(2),F(1)),(F(3),F(1)),(F(3,2),F(5,2)),(F(1,2),F(1,4))]
    assert classify(F(2),F(1))['lipschitz'] and not classify(F(2),F(1))['continuous_derivative']
    observed=set()
    for i in range(900):
        b=F(g.randint(1,9),g.randint(1,5))
        a=g.choice([b,b+1,F(1),F(g.randint(1,17),g.randint(1,6))])
        E=classify(a,b);C['profiles']+=1
        observed.add(tuple(E[k] for k in E if k!='sharp_holder'))
        assert not E['continuous_derivative'] or E['lipschitz']
        assert not E['lipschitz'] or (E['absolutely_continuous'] and E['differentiable_at_zero'])
        assert E['lipschitz']==(E['sharp_holder']==1)
        assert E['bounded_variation']==E['absolutely_continuous']
        # Exact sharp power class of series of spacing/variation and derivative terms.
        assert (1-a/b>=0)==(not E['bounded_variation'])
        rate=(b+1-a)/b
        assert (rate==0)==(E['lipschitz'] and not E['continuous_derivative'])
        C['regularity_question_changes_truth']+=len(set(E[k] for k in E if k!='sharp_holder'))>1
        C['lipschitz_but_not_c1']+=rate==0
        C['continuous_at_zero_but_not_differentiable']+=not E['differentiable_at_zero']
        C['ac_without_lipschitz']+=E['absolutely_continuous'] and not E['lipschitz']
    atomic(q.out,dict(route='oscillatory_regularity_question_scope',counts=C,boolean_regimes=len(observed),
       authored_special_cases=[dict(alpha=str(a),beta=str(b),**{k:str(v) if isinstance(v,F) else v for k,v in classify(a,b).items()}) for a,b in P],
       proof='At zero the difference quotient is x^(alpha-1) sin(x^-beta). At zero-sine cosine phases the derivative is ± beta x^(alpha-beta-1), so its limit is zero precisely above beta+1. For bounded variation, alternating unit sine phases force a lower bound summing n^(-alpha/beta), which diverges at or below alpha=beta; above alpha=beta, the absolute derivative is integrable and its integral representation extends across zero, implying absolute continuity. The sharp Hölder condition is the independent V575 certificate. Same function and domain, different requested predicates, no language-model performance claim.'))
if __name__=='__main__':main()
