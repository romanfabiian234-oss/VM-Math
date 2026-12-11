"""Mathematical certificates for source exam distractors without copying problem wording."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from affine_domain_threshold_v456 import interval
from integer_affine_goal_v451 import answer
from experiment_queue import atomic
from operator import lt,le,gt,ge,eq

ops={'<':lt,'<=':le,'>':gt,'>=':ge,'=':eq}
def compare(f,g,*,physical='grid',lower=0):
    def ev(p,t):
        a,b,op,c=p;return ops[op](F(a)*t+F(b),F(c))
    def convert(z):
        a,b,r,c=z;return [(1,'>=',lower),(F(a),r,F(c)-F(b))]
    facts,fault=convert(f),convert(g)
    x,y=(interval(t) for t in (facts,fault))
    if physical=='grid':
        p,q=(answer(t,(1,0),'exact') for t in (facts,fault))
        if p.get('bounds')==q.get('bounds'):return None
        finite={z for k in (p,q) if k['bounds'] is not None for z in k['bounds'] if z is not None}
        candidates=sorted({lower}|{n+i for n in finite for i in (-1,0,1) if n+i>=lower})
    else:
        if x==y:return None
        marks=sorted({F(lower)}|{p[0] for h in (x,y) if h is not None for p in h if p is not None})
        candidates=sorted(set(marks+[F(a+b,2) for a,b in zip(marks,marks[1:])]+[marks[-1]+1]))
    witness=next((t for t in candidates if ev(f,t)!=ev(g,t)),None)
    if witness is None:raise ValueError("different interval signature without witness")
    return dict(x=str(witness),target_holds=ev(f,witness),variant_holds=ev(g,witness))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    roots={
      '2018_33':('grid',(12,29,'>=',120),{'A':(29,12,'>=',120),'B':(12,29,'>=',120),'C':(12,29,'<=',120),'D':(29,12,'<=',120)},'B'),
      '2021_16':('grid',(50,400,'<=',1600),{'F':(50,400,'<=',1600),'G':(50,400,'>=',1600),'H':(400,50,'<=',1600),'J':(400,50,'>=',1600)},'F'),
      '2023_3':('continuous',(4,8,'<',30),{'A':(4,8,'<',30),'B':(4,8,'>',30),'C':(-4,8,'>',30),'D':(-4,8,'<',30)},'A'),
    }
    z={}
    for k,(mode,root,choices,key) in roots.items():
        tests={i:compare(root,x,physical=mode) for i,x in choices.items()}
        assert list(i for i,t in tests.items() if t is None)==[key]
        z[k]=dict(domain=mode,verified_correct_choice=key,variant_witnesses=tests)
    # These alternatives are new authored counterfactuals, not offered choices.
    altered=(4,8,'<=',30); root=roots['2023_3'][1]
    assert compare(root,altered,physical='grid') is None
    real=compare(root,altered,physical='continuous')
    assert real=={'x':'11/2','target_holds':False,'variant_holds':True}
    assert compare(roots['2021_16'][1],(50,400,'<',1600),physical='grid')['x']=='24'
    assert compare(roots['2018_33'][1],(12,29,'>',120),physical='grid') is None
    atomic(a.out,dict(route='domain_conditioned_authored_option_certificate',exam_roots=z,readings=3,
        counterfactual_grid_alias=real,
        caveat='Source options transcribed as math only; independent verification of formal relations, not a learned accuracy estimate. The inclusive/strict extension cases are authored controls.'))
if __name__=='__main__':main()
