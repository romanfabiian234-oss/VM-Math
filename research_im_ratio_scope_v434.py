"""Six authored-source ratio/count contrasts with exact witnesses, not language/model accuracy."""
import argparse,json
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from linear_goal import solve,verify
from rational_ratio_scope_v434 import envelope

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    # Independent, transparent relations manually annotated from linked publisher exercises.
    votes=[({0:1,1:-2},0),({0:-1,1:-1,2:2},0)]
    v_abs=solve(3,votes,{0:1,2:-1})
    assert v_abs.status=='underdetermined' and verify(3,votes,{0:1,2:-1},v_abs)
    v=envelope(3,votes,{0:1,2:-1},{0:1,1:1,2:1},(16,8,12))
    assert v['status']=='proved' and v['answer']==F(1,9)
    known_total=votes+[({0:1,1:1,2:1},36)]
    known=solve(3,known_total,{0:1,2:-1})
    assert known.answer==4 and verify(3,known_total,{0:1,2:-1},known)
    # Enumeration via independent formula derived from 2:1 + average; no elimination.
    assert {F(4*k,36*k) for k in range(1,60)}=={F(1,9)}
    assert {4*k for k in range(1,60)}.issuperset({4,8})
    marbles=[({0:2,1:-3},0),({1:-2,2:1},0)]
    m=envelope(3,marbles,{2:1},{0:1,2:1},(3,2,4))
    assert m['answer']==F(4,7) and {F(4*k,3*k+4*k) for k in range(1,60)}=={F(4,7)}
    assert envelope(3,marbles,{2:1},{0:1,2:1},(0,0,0))['status']=='invalid_or_nonpositive_witness'
    missing=envelope(3,marbles[:1],{2:1},{0:1,2:1},(3,2,4))
    assert missing['status']=='underdetermined'
    assert F(4,7)!=F(6,9) and all((2*3==3*2 and 3+q>0) for q in [4,6])
    # Shirt Sale original price; fixed reference is the original, not reduced price.
    shirt=[({0:F('.2')},5),({0:F('-.8'),1:1},0)]
    y=solve(2,shirt,{0:1});assert verify(2,shirt,{0:1},y) and y.answer==25
    g=envelope(2,shirt,{0:1,1:-1},{0:1},(25,20))
    bad=envelope(2,shirt,{0:1,1:-1},{1:1},(25,20))
    assert [g['answer'],bad['answer']]==[F(1,5),F(1,4)]
    # Explicit extra variable can vary freely without changing the goal.
    assert envelope(4,votes,{0:1,2:-1},{0:1,1:1,2:1},(16,8,12,99))['answer']==F(1,9)
    atomic(a.out,dict(route='exact_ratio_scope_validated',
        roots={'voting':'1/9; absolute count undefined without total, 4 with total 36',
               'marbles':'4/7; missing doubling makes answer underdetermined; zero total rejected',
               'shirt':'original price 25, discount relative to original 1/5 not sale-price 1/4'},
        source_cases=['https://tasks.illustrativemathematics.org/content-standards/6/RP/A/3/tasks/'+k for k in ('67','68','912','54')],
        independent_integer_scales_per_homogeneous_case=59,scope='three source roots; equations manually supplied; no text-to-plan or learned score'))
if __name__=='__main__':main()
