"""Named source case certificates for consistency vs missing information."""
import argparse,collections,random
from pathlib import Path
from integer_affine_goal_v451 import answer
from integer_equal_groups_v455 import solve
from research_umwp_answerability_v446 import SHA
from research_umwp_author_witness_v448 import data
from experiment_queue import atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    src={r['id']:r for r in data(a.source,SHA,True)}
    for i in (2582,2742,3005):assert not src[i]['answerable'] and src[i]['category']==2
    # Same cardinality occurs in both the departed group and the complement,
    # not two independent instances of the same literal value.
    birds=answer([(1,'>=',60),(1,'<=',89)],(2,-89),'exact')
    assert birds['state']=='underdetermined' and birds['witnesses']==((60,31),(61,33))
    # Distinguish requiring the stated additional group component from allowing 0.
    impossible=solve(12,3,None,4,1); weakened=solve(12,3,None,4,0);parent=solve(12,2,2,4,1)
    assert impossible=={'status':'inconsistent','feasible':[]}
    assert weakened=={'status':'certified','feasible':[(3,0)]}
    assert parent=={'status':'certified','feasible':[(2,2)]}
    trivia=solve(65-17,9,None,0,1)
    assert {(12,4),(16,3)}<=set(trivia['feasible'])
    r=random.Random(4551);verify=collections.Counter()
    for _ in range(1000):
        total=r.randrange(1,221);glo=r.randrange(1,20);ghi=r.choice([None,r.randrange(1,70)])
        k=r.randrange(12);low=r.randrange(4)
        oracle=[(g,n) for g in range(glo,(ghi or total)+1) for n in range(low,total+1) if g*(k+n)==total]
        got=solve(total,glo,ghi,k,low)
        assert got['feasible']==oracle
        verify[got['status']]+=1
    atomic(a.out,dict(route='exact_missing_vs_inconsistent_groups',controls=dict(verify),
        repeated_variable={'id':2582,'status':birds['state'],'witness_counts':[60,61],'answers':[31,33]},
        contradiction={'id':2742,'strict_positive_status':impossible['status'],'if_zero_allowed':weakened['feasible']},
        multi_solution_groups={'id':3005,'valid_distinct_semantic_assignments':trivia['feasible']},
        caveat='Source constraints and domain annotation explicit; finite divisor certificate, not a learned language or automatic annotation score.'))
if __name__=='__main__':main()
