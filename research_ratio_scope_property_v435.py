"""Exact affine ratio proof vs an independent rank-one determinant criterion."""
import argparse,collections,random
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from rational_ratio_scope_v434 import envelope

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=random.Random(765433)
    results=collections.Counter()
    for i in range(240):
        # At t=0, denominator d is strictly positive. Numerator/denominator
        # linear forms are encoded as two named dependent variables.
        d=rng.randrange(1,81); b=rng.randrange(-80,81); c=rng.randrange(-80,81)
        m=F(b*c,d) if i%2==0 else F(rng.randrange(-100,101),rng.randrange(1,6))
        n=[({0:-m,1:1},c),({0:-b,2:1},d)]
        z=envelope(3,n,{1:1},{2:1},(0,c,d))
        expected='proved' if m*d-b*c==0 else 'underdetermined'
        assert z['status']==expected
        if expected=='proved':
            assert z['answer']==F(c,d)
        else:
            seen=set()
            for t,num,den in z['witnesses']:
                assert den>0 and num==m*t+c and den==b*t+d
                seen.add(num/den)
            assert len(seen)==2
        results[expected]+=1
    for invalid in [(0,2,0),(0,2,-1),(0,8,9)]:
        a1=envelope(3,[({1:1},2),({2:1},1)],{1:1},{2:1},invalid)
        assert a1['status']=='invalid_or_nonpositive_witness'
        results['invalid_witness_rejected']+=1
    atomic(a.out,dict(route='verified_determinant_control',counts=dict(results),total=sum(results.values()),
         evidence='Independent md-bc criterion, exact arithmetic, constructed positive-D witness, no model eval.'))
if __name__=='__main__':main()
