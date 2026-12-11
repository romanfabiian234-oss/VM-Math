"""Independent price-branch coverage and count endpoints."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
from random import Random
from piecewise_affine_budget_v457 import feasible
from experiment_queue import atomic

def main():
    p=ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    tasks=[(370,100,9850,F(38),12500,169),(371,25,950,F('31.95'),1500,42)]
    roots=[]
    for i,k,f,d,b,n in tasks:
        pieces=[(1,k,0,f),(k+1,None,d,f-d*k)]
        assert feasible(pieces,b)==[(1,n)]
        bounds=[g for g in range(1,n+2) if f+d*max(0,g-k)<=b]
        assert bounds==list(range(1,n+1))
        assert feasible(pieces,f)==[(1,k)]
        assert feasible(pieces,f,strict=True)==[]
        assert feasible(pieces,f-F(1,100))==[]
        roots.append(dict(exercise=i,optimal_count=n,next_count_rejected=True,base_budget_inclusive=k,base_budget_strict='empty'))
    results={'cases':0,'holes':0}
    r=Random(4571)
    for i in range(750):
        rows=[]
        ends=sorted(r.sample(range(3,80),k=5))
        cut=[0]+ends[::2]+[100]
        for j,(lo,hi) in enumerate(zip(cut,cut[1:])):
            rows.append((lo,hi-1,r.randint(-12,12),r.randint(-150,750)))
        b=r.randint(-50,500);strict=i%2==0
        allowed=[n for n in range(100) if any(lo<=n<=hi and (c*n+d<b if strict else c*n+d<=b) for lo,hi,c,d in rows)]
        spans=feasible(rows,b,strict)
        reconstructed=[n for l,h in spans for n in range(l,h+1)]
        assert reconstructed==allowed
        results['cases']+=1;results['holes']+=len(spans)>1
    assert feasible([(2,None,-1,10)],3)==[(7,None)]
    for bad in [[(0,4,0,0),(4,5,1,0)],[(0,None,0,0),(4,5,1,0)]]:
        try:feasible(bad,0)
        except ValueError:pass
        else:raise AssertionError("overlap accepted")
    atomic(a.out,dict(route='exact_piecewise_integer_price_scope',roots=roots,controls=results,
        source='https://openstax.org/books/intermediate-algebra/pages/2-5-solve-linear-inequalities',
        limitation='Piece conditions and costs are explicitly provided. Synthetic oracle cases test mathematical code, not commercial advice or language understanding.'))
if __name__=='__main__':main()
