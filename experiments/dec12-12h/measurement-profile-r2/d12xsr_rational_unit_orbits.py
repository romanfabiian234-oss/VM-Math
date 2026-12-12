"""Typed coherent measured-unit coordinates, not a language parser.
Independent exact-stage arithmetic, no import of prior measurement module.
"""
from fractions import Fraction as F
from math import gcd
from collections import Counter
from pathlib import Path
import argparse,datetime,json

def div(x,y):return None if y==0 or x%y else x//y
def mul(x,y):return None if x is None or y is None else x*y
def revdiv(x,y):return None if y is None else div(x,y)
def execute(a,b,c):return(div(a*b,c),mul(div(a,c),b),mul(div(b,c),a),revdiv(a,div(c,b)),revdiv(b,div(c,a)))
def run():
 start=datetime.datetime.now(datetime.timezone.utc).isoformat();counts=Counter()
 for a in range(1,21):
  for r in range(1,13):
   for s in range(1,13):
    if gcd(r,s)!=1:continue
    final=s and a%s==0;A=a//s if final else None
    for t in range(1,21):
     b=t*r;c=t*s;vals=execute(a,b,c);target=F(a*r,s)
     expected=(final,final and A%t==0,s==1,final and r==1,final and t%A==0)
     assert tuple(x is not None for x in vals)==expected
     assert all(x==target for x in vals if x is not None)
     # Independent complete description of every rational k yielding integral b',c':
     # gcd(r,s)=1 entails denominator(k*t) divides both r and s, hence is1.
     for q in (1,2,3,5):
      for p in (1,2,3,7):
       k=F(p,q);nb=k*b;nc=k*c
       displayed=nb.denominator==nc.denominator==1
       assert displayed==((k*t).denominator==1)
       if displayed:
        new=execute(a,int(nb),int(nc));assert all(vals[i]==new[i]for i in(0,2,3))
        assert F(a*nb,nc)==target
        counts['integral_coordinate_transforms']+=1
     counts['orbit_coordinates']+=1;counts['final_integer_coordinates']+=final
 samples=[]
 for name,x,k,index,olddefined,newdefined in [('rate_first_coarsening_gain',(6,10,4),F(1,2),1,False,True),('inverse_rate_coarsening_loss',(6,4,6),F(1,2),4,True,False),('rate_first_refining_loss',(6,5,3),F(1000),1,True,False),('inverse_rate_refining_gain',(6,2,3),F(1000),4,False,True)]:
  a,b,c=x;new=(a,int(k*b),int(k*c));old=execute(*x);z=execute(*new);assert(old[index]is not None)==olddefined and(z[index]is not None)==newdefined
  assert F(a*b,c)==F(new[0]*new[1],new[2]);samples.append(dict(name=name,values=x,scale=[k.numerator,k.denominator],new_values=new,continuous_value=[F(a*b,c).numerator,F(a*b,c).denominator],changed_exact_path=index,before_defined=olddefined,after_defined=newdefined))
 return dict(route='typed_rational_unit_coordinate_orbits',generation='r2',start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=dict(counts),typed_synthetic_examples=samples,proof=['Fix a positive integer a in the unchanged output unit and two positive integer measured input magnitudes b,c in one common unit. A coherent unit change multiplies b,c by one positive rational k; only changes leaving both displayed magnitudes integer are considered.','Write b=t*r,c=t*s with positive coprime r,s. Every integral coordinate representation of the same measured ratio has b_new=t_new*r,c_new=t_new*s with positive integer t_new. Conversely k=t_new/t generates each representation. This follows because a rational factor multiplying both coprime integers to integers must itself be integer.','Continuous result is a*r/s, independent of t. It is integral iff s divides a. With A=a/s when integral, multiply-first is defined always; rate-first iff t divides A; scale-first iff s=1; invert-scale iff r=1; inverse-rate iff A divides t. All defined values equal a*r/s.','Without final integrality, scale-first cannot hold because s=1 would imply integrality. Thus executable domains for the three invariant paths are respectively s|a, s=1, and r=1 with s|a. The two remaining domains depend on representation t.','Integer refinements restrict t_new=k*t and give the earlier one-way loss/gain law. Rational coarsening can reverse both directions. No claim that every intermediate coordinate or every physical world is admissible for a discrete or staged problem.'],limits=['Arithmetic for explicitly declared same-unit continuous measurement, not automatic intent inference, natural-language prediction, or a new model result. No corpus/held text, fitting, source answer or model selection.','Output-integral projection and genuine physical indivisibility are distinct. This orbit analysis must not remove actual whole-item/batch/period/purchase prerequisites.','Positive rational unit conversion is an extra scope beyond the existing positive-integer refinement helper; does not silently change that helper contract, deployment or original exact metrics.','The finite replay checks the explicitly stated algebra on a bounded grid. Universal derivation is the accompanying gcd/divisibility argument, not inference from finite examples.'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 with a.out.open('x')as f:json.dump(run(),f,indent=2,sort_keys=True)
