from dataclasses import replace
from fractions import Fraction as Q
import unittest
from affine_box import affine as A
from affine_slice_min import minimize,verify


class ThinSlice(unittest.TestCase):
    box=((-2,2),(-2,2))

    def test_curved_goal_on_slanted_segment(self):
        p={(4,0):1,(2,0):-2,(0,2):1}
        guards=(A(1,1,-Q(1,11)),A(-1,-1,Q(1,11)))
        r=minimize(p,self.box,guards)
        self.assertEqual(r.status,"enclosed")
        self.assertTrue(verify(p,self.box,guards,r))
        self.assertEqual(sum(r.point),Q(1,11))
        self.assertLessEqual(r.hi-r.lo,Q(1,1000))
        self.assertFalse(verify(p,self.box,guards,replace(r,point=(0,0))))
        self.assertFalse(verify(p,self.box,guards,replace(r,proof=replace(r.proof,critical=()))))

    def test_point_and_empty_arbitrary_degree(self):
        p={(8,8):2}
        guards=(A(1,0,-2),A(0,1,-2))
        r=minimize(p,self.box,guards)
        self.assertEqual((r.status,r.hi,r.point),("exact",131072,(2,2)))
        self.assertTrue(verify(p,self.box,guards,r))
        guards=(*guards,A(-1,0,0))
        r=minimize(p,self.box,guards)
        self.assertEqual((r.status,r.hi),("infeasible",None))
        self.assertTrue(verify(p,self.box,guards,r))

    def test_bounded_fallback(self):
        self.assertIsNone(minimize({(4,0):1},self.box,(A(1,1,0),)))
        self.assertIsNone(minimize({(8,8):1},self.box,(A(1,1,0),A(-1,-1,0))))

    def test_goal_identity_when_constant_along_segment(self):
        p={(1,0):1,(0,1):1}
        guards=(A(1,1,0),A(-1,-1,0))
        r=minimize(p,self.box,guards)
        self.assertEqual((r.status,r.hi),("exact",0))
        self.assertTrue(verify(p,self.box,guards,r))
