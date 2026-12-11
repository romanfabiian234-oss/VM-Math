"""Direction- and domain-aware objective grading with an independent rational certificate."""
import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from functools import reduce
from math import gcd,lcm
from random import Random
from experiment_queue import atomic

def grade(spec,answer,cert):
    ids,rows,c,sense,grid=spec
    if set(answer) - {'coordinates','objective'}:return 'malformed_answer'
    co=answer.get('coordinates')
    if co is None:return 'missing_witness'
    if not isinstance(co,dict) or set(co)!=set(ids):return 'incomplete_or_unknown_coordinates'
    if any(type(a) not in (int,str,F) for a in co.values()):return 'not_exact'
    try:
        x=[F(co[i]) for i in ids]
        objective=F(answer['objective']) if type(answer.get('objective')) in (int,str,F) else None
    except (ValueError,ZeroDivisionError):return 'not_exact'
    if min(x)<0 or (grid and any(q.denominator!=1 for q in x)):return 'outside_declared_domain'
    ps=lambda a,b:sum(x*y for x,y in zip(a,b,strict=True))
    if any(ps(a,x)>b for a,b in rows):return 'violates_premise'
    score=ps(c,x)
    if objective is None or score!=objective:return 'objective_mismatch'
    if cert is None:return 'feasible_uncertified'
    if not isinstance(cert,(tuple,list)) or len(cert)!=len(rows) or any(type(u) not in (int,F) or u<0 for u in cert):return 'invalid_certificate'
    sigma=1 if sense=='max' else -1
    # A nonnegative weighted sum of valid upper constraints gives an upper bound on sigma*c.
    weighted=[sum(u*coeff[j] for u,(coeff,b) in zip(cert,rows,strict=True)) for j in range(len(ids))]
    if any(v<sigma*w for v,w in zip(weighted,c,strict=True)):return 'invalid_certificate'
    bound=ps(cert,[b for a,b in rows])
    if grid:
        coeff=list(map(F,c)); d=lcm(*(x.denominator for x in coeff))
        numerator=reduce(gcd,[abs(int(z*d)) for z in coeff],0)
        if numerator:
            q=F(numerator,d)
            bound=(bound//q)*q
        else:bound=F(0)
    return 'optimal_certified' if sigma*score==bound else 'feasible_uncertified'

def ans(ids,x,z):return dict(coordinates=dict(zip(ids,x,strict=True)),objective=z)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    id226=('a','b','c','d')
    mix=(id226,[( (1,1,1,1),500),((-1,-1,-1,-1),-500),((-8,-6,-5,-3),-3500),
        ((-9,-7,-5,-4),-2500),((-8,-5,-6,-5),-3000)],(150,110,90,50),'min',False)
    valid_min=(10,0,20,0,0)
    source_results={
      'blend_a':grade(mix,ans(id226,(250,250,0,0),65000),valid_min),
      'blend_b':grade(mix,ans(id226,(400,0,0,100),65000),valid_min),
      'value_without_vector':grade(mix,{'objective':65000},valid_min),
      'bad_vector_same_value':grade(mix,ans(id226,(200,100,100,100),65000),valid_min),
      'shape_wrong_count':grade(mix,{'coordinates':{'a':400,'d':100},'objective':65000},valid_min),
    }
    assert source_results=={'blend_a':'optimal_certified','blend_b':'optimal_certified','value_without_vector':'missing_witness','bad_vector_same_value':'violates_premise','shape_wrong_count':'incomplete_or_unknown_coordinates'}
    ids=('x','y','z')
    auto=(ids,[((3,6,10),20000),((60,80,50),240000)],(2000,3000,4000),'max',True)
    cert=(F(14000,45),F(4000,225))
    assert grade(auto,ans(ids,(3110,0,1067),10488000),cert)=='optimal_certified'
    # Integer objective certificate is valid over the larger set; optional activation checked too.
    assert all(v==0 or v>=1000 for v in (3110,0,1067))
    assert grade((*auto[:-1],False),ans(ids,(3110,0,1067),10488000),cert)=='feasible_uncertified'
    assert grade(auto,ans(ids,(F(28000,9),0,F(3200,3)),F(94400000,9)),cert)=='outside_declared_domain'
    assert grade(auto,ans(ids,(1333,1000,1000),9666000),cert)=='feasible_uncertified'
    rng=Random(478); valid=0; rejects=0; wrong=0
    for i in range(1800):
        n=rng.randrange(2,18);t=rng.randrange(0,2*n+1)
        p,q=rng.choices(range(1,13),k=2)
        sigma=1 if i%2 else -1;c=(sigma*p,sigma*q)
        # A simple simplex with alternative maximizing witnesses if p=q.
        spec=(('x','y'),[((1,1),n),((1,1),t)],c,'max' if sigma==1 else 'min',True)
        cap=min(n,t); u=max(p,q)
        dual=(u,0) if n<=t else (0,u)
        brute=[(p*x+q*y,x,y) for x,y in product(range(cap+1),repeat=2) if x+y<=cap]
        high=max(z for z,x,y in brute)
        for z,x,y in brute:
            if z==high:
                assert grade(spec,ans(('x','y'),(x,y),sigma*z),dual)=='optimal_certified';valid+=1
        for f in [
            grade(spec,ans(('x','y'),(cap+1,0),sigma*high),dual),
            grade(spec,ans(('x','y'),(F(1,2),0),sigma*high),dual),
            grade(spec,ans(('x','y'),(0,0),sigma*high+1),dual),
            grade(spec,{'coordinates':{'x':cap},'objective':sigma*high},dual),
        ]:
            assert f not in ('optimal_certified','feasible_uncertified'); rejects+=1
        bx,by=(cap,0) if p>=q else (0,cap)
        assert grade(spec,ans(('x','y'),(bx,by),sigma*high),(0,0))=='invalid_certificate';wrong+=1
    atomic(args.out,dict(route='scoped_primal_dual_grader',case_226=source_results,
       case_278={'integer_witness_optimal':True,'continuous_bound_not_equal':True,'published_point_not_certified_for_optional_activation':True},
       control_roots=1800,optimal_witnesses_accepted=valid,malformed_infeasible_or_misscored_rejected=rejects,
       invalid_duals_rejected=wrong,note='Optimum falls back to unknown if no sound tight bound. Verifies typed statements; no trust in raw answer keys or automatic extraction.'))
if __name__=='__main__':main()
