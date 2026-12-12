import unittest
from collections import Counter
from itertools import product
from math import gcd,lcm
from d12xar_inverse_premises import partner,divisor

def g(a,c,m):return partner(known=a,common=c,multiple=m)
def q(n,b,r):return divisor(dividend=n,quotient=b,remainder=r)

def grids():
    # Every possible partner divides m. When b!=0, d is positive and
    # <= |n-r|. When b=0, the range below includes at least two witnesses
    # whenever a solution exists. No algebraic candidate is used as oracle.
    counts=Counter()
    for a,c,m in product(range(1,31),repeat=3):
        truth=tuple(v for v in range(1,m+1)if gcd(a,v)==c and lcm(a,v)==m)
        z=g(a,c,m)
        assert len(truth)<=1 and (z.unique_value,z.witnesses)==(next(iter(truth),None),truth)
        assert z.status==('unique'if truth else'impossible')
        counts['gcd_'+z.status]+=1
        if not truth and (c*m)%a==0:
            counts['gcd_integer_false_positive']+=1
            if a%c==0 and m%a==0:counts['gcd_two_divisibilities_insufficient']+=1
    for n,b,r in product(range(-28,29),range(-8,9),range(-1,9)):
        truth=tuple(v for v in range(1,max(abs(n-r),r+2)+1)if divmod(n,v)==(b,r))
        z=q(n,b,r)
        assert z.status==('unique'if len(truth)==1 else'nonunique'if truth else'impossible')
        assert (z.unique_value,z.witnesses)==(truth[0]if len(truth)==1 else None,truth[:2])
        counts['euclid_'+z.status]+=1
        if not truth and b and (n-r)%b==0 and (n-r)//b>0:
            counts['euclid_positive_integer_false_positive']+=1
    return counts

class Premises(unittest.TestCase):
    def test_crosscheck(self):
        c=grids();self.assertGreater(c['gcd_two_divisibilities_insufficient'],0)
        self.assertGreater(c['euclid_positive_integer_false_positive'],0)

    def test_same_numeric_candidate(self):
        self.assertEqual(g(10,2,30).unique_value,6)
        self.assertEqual(g(6,2,18).reason,'noncoprime_reduced_factors')
        self.assertEqual(q(19,4,3).unique_value,4)
        self.assertEqual(q(20,4,4).reason,'remainder_not_below_divisor')

    def test_zero_quotient(self):
        self.assertEqual(q(0,0,0).witnesses,(1,2))
        self.assertEqual(q(7,0,7).witnesses,(8,9))
        self.assertEqual(q(6,0,7).status,'impossible')
        self.assertIsNone(q(7,0,7).unique_value)

    def test_signed_quotient(self):
        self.assertEqual(q(-7,-2,1).unique_value,4)
        self.assertEqual(q(-7,-1,-3).status,'impossible')
        self.assertEqual(q(2,-1,4).status,'impossible')

    def test_unbounded(self):
        k=2**170
        self.assertEqual(g(5*k,k,35*k).unique_value,7*k)
        self.assertEqual(q(-8*k+3,-8,3).unique_value,k)

    def test_domain(self):
        self.assertEqual(g(0,2,3).status,'impossible')
        self.assertEqual(g(-5,1,5).status,'impossible')
        self.assertEqual(g(5,1,6).status,'impossible')
        self.assertEqual(g(5,2,10).status,'impossible')
        self.assertEqual(q(8,3,0).status,'impossible')
        self.assertEqual(q(0,2,0).status,'impossible')
        class Sub(int):pass
        for v in [True,None,1.,'1',Sub(1)]:
            for f in (g,q):
                for i in range(3):
                    a=[1,2,3];a[i]=v
                    with self.assertRaises(ValueError):f(*a)
if __name__=='__main__':unittest.main()
