from fractions import Fraction as Q
from dataclasses import replace
import unittest
from constrained_box import seek,check


class Constraint(unittest.TestCase):
    def test_proof_covers_excluded_boxes(self):
        p={(1,0):1};b=((-1,1),(-1,1))
        c=({(1,0):1,(0,0):Q(-1,2)},)
        z=seek(p,b,c,seeds=((Q(1,2),0),),budget=12)
        self.assertTrue(check(p,b,c,z))
        self.assertFalse(check(p,b,c,replace(z,leaves=z.leaves[:-1])))

    def test_lack_of_sample_not_automatically_infeasible(self):
        p={(2,0):1};b=((-1,1),(-1,1))
        c=({(1,0):1,(0,0):Q(-1,13)},{(1,0):-1,(0,0):Q(1,13)})
        self.assertEqual(seek(p,b,c,budget=1).status,"feasibility_unknown")
