import unittest
from rational_extrema import rational_range


class RatExtrema(unittest.TestCase):
    def test_hole_does_not_turn_into_a_pole(self):
        # (x-1)^2/(x-1) has the continuous extension x-1 and one missing x.
        y=rational_range((1,-2,1),(-1,1),0,2)
        self.assertEqual((y.kind,y.minimum,y.maximum),("enclosed",(-1,-1),(1,1)))
        self.assertEqual(len(y.holes),1)

    def test_infinity_sign_respects_available_sides(self):
        self.assertEqual(rational_range((1,),(-1,1),1,2).infinities,(1,))
        self.assertEqual(rational_range((1,),(-1,1),0,2).infinities,(-1,1))
        self.assertEqual(rational_range((1,),(-1,1),1,1).kind,"empty_domain")

    def test_singularity_certificate_rejects_changed_direction(self):
        from dataclasses import replace
        from rational_extrema import verify_range
        p=(1,);q=(-1,1)
        r=rational_range(p,q,1,2)
        self.assertTrue(verify_range(p,q,1,2,r))
        self.assertFalse(verify_range(p,q,1,2,replace(r,infinities=(-1,))))
