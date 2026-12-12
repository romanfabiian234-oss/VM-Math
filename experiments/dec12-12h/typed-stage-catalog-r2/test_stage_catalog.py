"""Finite completeness and declared-policy regression, no model or corpus."""
import unittest
from itertools import permutations,product
from fractions import Fraction as F
import d12xsr_stage_catalog_capacity as C
POLICY=dict(indivisible_items=True,equal_periods=True,no_carry_over=True)

def binary(a,b,u):
 if a is None or b is None:return None
 if u==0:return a+b
 if u==1:return a-b
 if u==2:return a*b
 if b==0:return None
 q=F(a,b);return q.numerator if q.denominator==1 else None

def independent_ordered_catalog(x):
 # Root's pair can occur LEFT or RIGHT. This intentionally retains the
 # redundant reversed addition/multiplication alternatives (192syntax paths).
 out=[]
 for i,j,k in permutations(range(3)):
  for u,v in product(range(4),repeat=2):
   z=binary(x[i],x[j],u)
   out.extend([binary(z,x[k],v),binary(x[k],z,v)])
 assert len(out)==192
 return out

class Contract(unittest.TestCase):
 def test_explicit_policy(self):
  self.assertEqual(POLICY,dict(indivisible_items=True,equal_periods=True,no_carry_over=True))
  # This diagnostic does NOT claim to infer these choices from English.
  for n,d,p in [(3,6,10),(4,3,6),(8,3,12),(12,2,8)]:
   cap=sum((j+1)*d<=p for j in range(p//d+1))
   groups=next(q for q in range(n+1)if q*cap>=n)
   self.assertEqual(groups,C.needed(n,d,p))
 def test_complete_allowed_catalog(self):
  self.assertEqual(len(set(C.PLANS)),6*4*6)
  expected={t+(u,v)for t in permutations(range(3))for u in range(4)for v in range(6)}
  self.assertEqual(set(C.PLANS),expected)
  # Any 3leaf/2binaryop tree has one inner pair and one root leaf.
  # Standard four roots with either pair side have192syntax alternatives;
  # reversed + and * duplicate the ordinary root ->144encoded programs.
  for x in [(3,6,10),(4,3,6),(8,3,12),(12,2,8),(5,2,8)]:
   left={C.runplan(x,p)for p in C.PLANS};right=set(independent_ordered_catalog(x))
   self.assertEqual(left,right)
 def test_fixed_absent_output(self):
  x=(3,6,10);self.assertEqual(C.needed(*x),3)
  self.assertNotIn(3,independent_ordered_catalog(x))
  self.assertEqual((3*6+10-1)//10,2)
 def test_divisible_clean_comparators(self):
  for x in [(4,3,6),(8,3,12),(12,2,8)]:
   n,d,p=x;self.assertEqual(p%d,0);self.assertEqual((n*d)%p,0)
   self.assertEqual(C.needed(*x),(n*d)//p)
   self.assertEqual(C.runplan(x,(0,1,2,2,3)),C.needed(*x))
  # Divisible item duration does not remove final partial-period ceiling.
  self.assertEqual(C.needed(5,2,8),2);self.assertEqual(F(5*2,8),F(5,4))
 def test_nonapplicable_policies(self):
  n,d,p=3,6,10
  no_split=C.needed(n,d,p);pooled=(n*d+p-1)//p
  self.assertEqual((no_split,pooled),(3,2))
  # If work IS splittable across boundaries, this2 is the correct other policy.
  # Unequal periods also violate declaration: lengths(12,6) can hold2+1items.
  self.assertEqual(12//d+6//d,3)
  # Same total duration does not determine the count under equal-period rule.
  self.assertNotEqual(12//d+6//d,(9//d)+(9//d))
 def test_coordinate_change(self):
  for n,d,p,k in product(range(1,7),range(1,7),range(1,13),(1,2,10)):
   self.assertEqual(C.needed(n,d,p),C.needed(n,k*d,k*p))

if __name__=='__main__':unittest.main()
