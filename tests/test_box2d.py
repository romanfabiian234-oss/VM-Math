from dataclasses import replace
from fractions import Fraction as Q
import unittest
from box2d import seek,check,bernstein,half_matrix,split


class BoxBounds(unittest.TestCase):
    def test_missing_leaf_rejected(self):
        p={(2,0):1,(0,2):1}
        box=((-1,1),(-1,1))
        z=seek(p,box)
        self.assertTrue(check(p,box,z,"bernstein"))
        self.assertFalse(check(p,box,replace(z,leaves=z.leaves[:-1]),"bernstein"))

    def test_subdivision_matches_independent_conversion(self):
        p={(2,1):Q(1,7),(1,0):Q(1,3)}
        box=((Q(-3),Q(2)),(Q(-1),Q(5)))
        u=bernstein(p,box)
        for i in (0,1):
            self.assertEqual(half_matrix(u,i),tuple(bernstein(p,b) for b in split(box,i)))

    def test_budget_returns_a_valid_gap(self):
        p={(2,0):1,(0,2):1,(1,0):Q(-3,5)}
        box=((-1,1),(-1,1))
        v=seek(p,box,budget=1)
        self.assertEqual(v.status,"budget")
        self.assertTrue(check(p,box,v,"bernstein"))

    def test_centering_proof_preserved_under_large_coordinate_translation(self):
        from box_translation_probe import move
        p={(2,0):1,(0,2):1}
        b=((-1,1),(-1,1))
        a=seek(p,b,method="centered")
        shifted=move(p,50,-27)
        z=seek(shifted,((49,51),(-28,-26)),method="centered")
        self.assertEqual((a.lo,a.hi),(z.lo,z.hi))
        self.assertTrue(check(shifted,((49,51),(-28,-26)),z,"centered"))

    def test_monotone_face_for_single_direction_with_interior_other_axis(self):
        p={(1,0):1,(0,2):1}
        box=((Q(0),Q(5)),(Q(-1),Q(1)))
        a=seek(p,box,method="monotone")
        self.assertEqual(a.witness,(0,0))
        self.assertTrue(check(p,box,a,"monotone"))
