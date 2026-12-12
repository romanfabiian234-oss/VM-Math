"""Does a fixed exact two-operation chart even contain a typed packing answer?
A diagnostic reference formula only; not a new user-facing stage solver.
"""
from itertools import permutations,product
from collections import Counter
from pathlib import Path
import argparse,datetime,json
PLANS=tuple(t+(u,v)for t in permutations(range(3))for u in range(4)for v in range(6))
def op(a,b,u):
 if a is None or b is None:return None
 if u==0:return a+b
 if u==1:return a-b
 if u==2:return a*b
 return None if b==0 or a%b else a//b
def runplan(x,p):
 i,j,k,u,v=p;m=op(x[i],x[j],u)
 return op(m,x[k],v)if v<4 else op(x[k],m,1 if v==4 else 3)
def needed(n,d,p):
 # Independent bin occupancy reference: no student or presentation can split.
 capacity=p//d
 if capacity==0:return None
 q,r=divmod(n,capacity);return q+bool(r)
def audit():
 start=datetime.datetime.now(datetime.timezone.utc).isoformat();assert len(PLANS)==144;counts=Counter();missing=None;pooled_witness=None;partition=[]
 for n,d,p in product(range(1,13),range(1,9),range(1,17)):
  if p<d or len({n,d,p})!=3:continue
  x=(n,d,p);gold=needed(*x);pool=(n*d+p-1)//p;values={runplan(x,z)for z in PLANS};values.discard(None)
  counts.update(typed_worlds=1,pooled_ceiling_differs=pool!=gold,absent_from_entire_catalog=gold not in values,catalog_contains_value=gold in values)
  if gold not in values and missing is None:missing=dict(input=x,gold=gold,pooled=pool,unique_legal_outputs=sorted(values))
  if pool!=gold and gold not in values and pooled_witness is None:pooled_witness=dict(input=x,gold=gold,pooled=pool,unique_legal_outputs=sorted(values))
 # Explicit independently transparent witness (3students,6min/student,10min/period).
 x=(3,6,10);gold=needed(*x);values=sorted({v for p in PLANS if(v:=runplan(x,p))is not None});assert gold==3 and(3*6+10-1)//10==2 and 3 not in values
 # Exhaustive path output list makes the finite non-representability certificate inspectable.
 allpaths=[dict(plan=p,value=runplan(x,p))for p in PLANS];assert len(allpaths)==144
 # Positive uniform coordinate changes of the two minute quantities preserve true capacity.
 for n,d,p,k in product(range(1,9),range(1,9),range(1,17),(1,2,10,1000)):
  assert needed(n,d,p)==needed(n,k*d,k*p);counts['same_time_unit_invariances']+=1
 return dict(route='typed_stage_operator_catalog_coverage',generation='r2',start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=dict(counts),fixed_typed_witness=dict(input=x,slots=['number_of_students','minutes_per_indivisible_presentation','minutes_per_period'],gold=gold,pooled_ceiling=2,legal_output_set=values,all144_paths=allpaths),first_absent=missing,first_pooled_and_absent=pooled_witness,proof=['Declared contract: one student presentation occupies d consecutive minutes inside a single p-minute period; no presentation can split across period boundaries; n,d,p positive integers and p>=d. Thus each period holds floor(p/d) whole presentations and minimal required periods are ceil(n/floor(p/d)).','For n=3,d=6,p=10, each period holds at most one presentation;3periods necessary and sufficient. Pooled total-time ceiling yields2but cannot accommodate3indivisible6-minute slots.','All144 allowed exact two-operation plans over three distinct leaves, four inner operations, and six outer orientations are exhaustively enumerated. Their full output list at(3,6,10)contains no3, including signed intermediate results and all reverse subtraction/division orientations.','Because no permitted program outputs the correct result even at this one admissible input, no member of this catalog can implement the declared function on its full domain. Even per-input omniscient plan selection cannot solve this point. This is an operator coverage failure, not merely wrong learned grounding.'],limits=['Diagnostic arithmetic only, not a duplicated user-facing solver; use existing typed-ratio-stages-r2 for declared capacity/coverage stages and explicit preconditions. Cross-reference ../measurement-profile-r2/ for coherent same-unit transformations.','Input contract is synthetic and explicitly declared. It does not assert that every natural reference to a period forbids splitting or that a particular TRAIN label is erroneous.','No new learned accuracy, training, held examples, prompt tuning, original-default change, or source label revision. Numeric candidate coverage at other points is not semantic adequacy.','The finite grid gives descriptive counts within this synthetic declared domain, not corpus prevalence. One fully enumerated absent-output witness is sufficient for the catalog non-representability proof.'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);a=p.parse_args()
 with a.out.open('x')as f:json.dump(audit(),f,indent=2,sort_keys=True)
