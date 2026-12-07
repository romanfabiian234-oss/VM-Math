import unittest
from dataclasses import replace
from fractions import Fraction as Q
from affine_box import affine as A,minimize,verify


class AffineBox(unittest.TestCase):
    box=((-1,1),(-1,1))

    def test_thin_oblique_stationary(self):
        p={(2,0):1,(0,2):1}
        g=(A(1,2,-1),A(-1,-2,1))
        r=minimize(p,self.box,g)
        self.assertEqual((r.optimum,r.point,len(r.vertices)),(Q(1,5),(Q(1,5),Q(2,5)),2))
        self.assertTrue(verify(p,self.box,g,r))
        self.assertFalse(verify(p,self.box,g,replace(r,optimum=Q(0))))
        self.assertFalse(verify(p,self.box,g,replace(r,candidates=r.vertices)))

    def test_origin_or_empty_on_boundary(self):
        p={(1,0):-1}
        g=(A(1,0,-1),A(0,1,-1))
        r=minimize(p,self.box,g)
        self.assertEqual((r.optimum,r.point),(-1,(1,1)))
        self.assertTrue(verify(p,self.box,g,r))
        s=minimize(p,self.box,(*g,A(-1,0,0)))
        self.assertIsNone(s.point)
        self.assertTrue(verify(p,self.box,(*g,A(-1,0,0)),s))
        self.assertFalse(verify(p,self.box,g,s))

    def test_two_dimensional_indefinite(self):
        p={(2,0):1,(0,2):-1}
        g=(A(1,1,0),)
        r=minimize(p,self.box,g)
        self.assertEqual(r.optimum,-1)
        self.assertTrue(verify(p,self.box,g,r))

    def test_later_cut_trims_thin_domain(self):
        p={(1,0):1,(0,1):1}
        g=(A(1,-1,0),A(-1,1,0),A(1,0,Q(-1,3)))
        r=minimize(p,self.box,g)
        self.assertEqual(r.point,(Q(1,3),Q(1,3)))
        self.assertTrue(verify(p,self.box,g,r))
        self.assertEqual(r,minimize(p,self.box,tuple(reversed(g))))

    def test_bad_precondition(self):
        with self.assertRaises(ValueError):
            minimize({(2,1):1},self.box,())
        with self.assertRaises(ValueError):
            minimize({},self.box,({(2,0):1},))
