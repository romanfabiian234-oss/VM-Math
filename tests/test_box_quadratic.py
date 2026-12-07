from fractions import Fraction as Q
import unittest
from box_quadratic import minimize,verify


class BoxQuadratic(unittest.TestCase):
    def test_boundary_minimum_with_rational_interior_coordinate(self):
        p={(2,0):1,(1,0):1,(0,2):1,(0,1):Q(-2,3)}
        b=((0,1),(-1,1))
        r=minimize(p,b)
        self.assertEqual((r.point,r.optimum),((0,Q(1,3)),Q(-1,9)))
        self.assertTrue(verify(p,b,r))

    def test_singular_stationary_line(self):
        b=((-1,1),(-1,1))
        p={(2,0):1,(1,1):-2,(0,2):1}
        self.assertEqual(minimize(p,b).optimum,0)
