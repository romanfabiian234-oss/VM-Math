import math
import unittest

import torch

from field_spacing import gap_penalty, select


class SpacingTests(unittest.TestCase):
    def test_even_rotated_ring_has_no_penalty(self):
        angles=torch.arange(16)*math.tau/16
        for rotation in (0,1.37,2.978):
            self.assertEqual(float(gap_penalty(angles+rotation)),0.0)

    def test_near_duplicate_produces_finite_nonzero_gradient(self):
        angles=(torch.arange(16,dtype=torch.float64)*math.tau/16)
        angles[1]=.01
        angles.requires_grad_()
        penalty=gap_penalty(angles)
        self.assertGreater(float(penalty.detach()),0)
        penalty.backward()
        self.assertTrue(bool(torch.isfinite(angles.grad).all()))
        self.assertGreater(float(angles.grad.abs().max()),0)
        self.assertAlmostEqual(float(penalty.detach()),float(gap_penalty(angles.detach()+6.28)))

    def test_independent_selection_does_not_reuse_joint_winner(self):
        dev=[[9,0],[8,10],[10,2]]
        self.assertEqual(select(dev,"joint"),(1,1))
        self.assertEqual(select(dev,"independent"),(2,1))
        self.assertEqual(select([[1,1],[1,1]],"independent"),(0,0))
