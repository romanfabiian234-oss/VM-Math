import unittest
from itertools import combinations,product
from fractions import Fraction
import d12xar_dimensions as D
class Unit(unittest.TestCase):
    def test_exact_atlas(self):
        matrix=D.atlas()
        self.assertEqual(len(matrix),144)
        systems=[D.constraints(p)for p in D.PLANS]
        for p,rows,mask in zip(D.PLANS,systems,matrix,strict=True):
            dim=D.assignment(p)
            r=len(D.rref(rows)[0]);self.assertEqual(len(dim[0])+r,4)
            self.assertEqual(tuple(D.allows(q,dim)for q in D.PLANS),mask)
            self.assertTrue(D.allows(p,dim))
            self.assertEqual(tuple(len(D.rref(rows+s)[0])==r for s in systems),mask)

    def test_no_overclaim(self):
        add=(0,1,2,0,0);diff=(0,1,2,1,0)
        self.assertTrue(D.obstructed(add,diff)and D.obstructed(diff,add))
        self.assertEqual(D.assignment(add),((1,),(1,),(1,),(1,)))
        # a*b/c, (a/c)*b and b/(c/a) have the same exponents.
        f=(0,1,2,2,3);g=(0,2,1,3,2);h=(2,0,1,3,5)
        for p,q in product((f,g,h),repeat=2):self.assertTrue(D.obstructed(p,q))
        self.assertFalse(D.obstructed(f,add))
        self.assertTrue(D.obstructed(add,f))
        # Every dimensionless setting admits every formula; it does not
        # multiply percentages by 1/100 or validate a formula's meaning.
        self.assertTrue(all(D.allows(p,((0,),)*4)for p in D.PLANS))

    def test_unknown_is_not_zero(self):
        p=(0,1,2,0,2)
        x,y=(1,0),(0,1)
        self.assertTrue(D.allows(p,(None,x,y,(1,1))))
        self.assertFalse(D.allows(p,((0,0),x,y,(1,1))))
        self.assertFalse(D.allows(p,(x,y,None,None)))
        self.assertFalse(D.allows(p,(None,x,y,y)))
        self.assertTrue(D.allows(p,(None,None,y,y)))
        q=(0,1,2,2,0)
        self.assertTrue(D.allows(q,(x,None,y,y)))
        self.assertFalse(D.allows(q,(x,None,y,x)))
    def test_integer_scaling(self):
        rows=((2,0,1,0),(0,3,0,-1))
        vectors=D.kernel(rows)
        self.assertEqual(set(vectors),{(-1,0,2,0),(0,1,0,3)})
    def test_bad_input(self):
        for arg in [(None,)*3,((1,),None,None,(1,2)),((True,),None,None,None),((1.,),None,None,None)]:
            with self.assertRaises(ValueError):D.allows(D.PLANS[0],arg)
        for p in [(1,1,0,0,0),(0,1,2,1,6),(False,1,2,1,3)]:
            with self.assertRaises(ValueError):D.obstructed(p,D.PLANS[0])
if __name__=='__main__':unittest.main()
