from fractions import Fraction as Q
import unittest
from dataclasses import replace
from box_convex import fast_min,verify_support


class ConvexBounds(unittest.TestCase):
    def test_invalid_side_cannot_be_asserted(self):
        p={(2,0):1,(0,2):2,(1,0):Q(-1,3)}
        b=((-1,1),(-1,1))
        v=fast_min(p,b)
        self.assertTrue(verify_support(p,b,v))
        self.assertLessEqual(v.lo,Q(-1,36))
        self.assertGreaterEqual(v.hi,Q(-1,36))
        self.assertFalse(verify_support(p,b,replace(v,mu=Q(20))))

    def test_positive_detector_is_not_used_on_saddle(self):
        self.assertEqual(fast_min({(1,1):1},((-1,1),(-1,1))).status,"not_certified")

    def test_uncertified_single_box_can_be_resolved_but_not_forged(self):
        p={(4,0):1,(0,4):1,(2,0):1,(0,2):1}
        b=((-2,2),(-2,2))
        row=fast_min(p,b,deep=True)
        self.assertTrue(row.tiles)
        self.assertTrue(verify_support(p,b,row))
        self.assertFalse(verify_support(p,b,replace(row,tiles=row.tiles[:-1])))
