from dataclasses import replace
from fractions import Fraction as Q
import unittest
from affine_box import affine as A
from affine_convex import minimize,verify
from affine_convex_probe import make


class AffineConvex(unittest.TestCase):
    box=((-1,1),(-1,1))

    def test_lazy_edge_recovers_known_minimum(self):
        x,y=Q(1,7),Q(2,11)
        p=make(x,y,1,-3,2)
        g=(A(1,-3,-x+3*y),)
        n=minimize(p,self.box,g,edge="never",tol=Q(1,10000))
        r=minimize(p,self.box,g,tol=Q(1,10000))
        self.assertEqual((n.status,r.status),("valid_bound","enclosed"))
        self.assertTrue(r.lo<=0<=r.hi)
        self.assertTrue(verify(p,self.box,g,r,tol=Q(1,10000)))
        self.assertFalse(verify(p,self.box,g,replace(r,lo=Q(1))))
        self.assertFalse(verify(p,self.box,g,replace(r,point=(Q(0),Q(1)))))
        self.assertFalse(verify(p,self.box,g,replace(r,tiles=())))

    def test_concavity_and_complexity_fallback(self):
        for p in ({(4,0):-1},{(5,0):1}):
            self.assertEqual(minimize(p,self.box,()).status,"not_certified")
