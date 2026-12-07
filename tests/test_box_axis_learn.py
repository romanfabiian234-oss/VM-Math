import unittest
import numpy as np
from box2d import bernstein
from box_axis_learn import vector


class SharedFeature(unittest.TestCase):
    def test_swap_axes_matches_shared_features(self):
        p={(2,0):1,(0,2):3,(1,1):2}
        b=((0,2),(-3,1))
        z=bernstein(p,b)
        self.assertTrue(np.allclose(vector(b,z)[::-1],vector(b[::-1],tuple(zip(*z)))))
