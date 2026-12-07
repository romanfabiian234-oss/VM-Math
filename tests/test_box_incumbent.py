import unittest
from box_incumbent import propose
from box2d import seek,check


class FeasibleSeed(unittest.TestCase):
    def test_supplied_infeasible_point_is_rejected(self):
        p={(2,0):1,(0,2):1}
        b=((-1,1),(-1,1))
        raw=propose(p,b)
        self.assertTrue(check(p,b,seek(p,b,starting=raw),"bernstein"))
        with self.assertRaises(ValueError):
            seek(p,b,starting=((7,8),))
