import unittest

import numpy as np
import torch

from learned_operation_triplets import OperationTriplets,triplet_loss
from train_constant_planner import batch


class TripletWidthTest(unittest.TestCase):
    def test_default_compatible_and_wider_runs_backward(self):
        torch.manual_seed(19)
        old=OperationTriplets(20,True,True)
        torch.manual_seed(19)
        narrow=OperationTriplets(20,True,True,d=96)
        wide=OperationTriplets(20,True,True,d=128)
        self.assertEqual(old.dot_scale,9.8)
        for x,y in zip(old.state_dict().values(),narrow.state_dict().values(),strict=True):
            self.assertTrue(torch.equal(x,y))
        b=batch([([2,6,7],[1,2],[(1,(0,),(1,))])],np.arange(1))
        y=wide(*b[:3],b[3].shape[1],with_cube=True)
        score=triplet_loss(y[0],y[-1],*b[3:])
        score.backward()
        self.assertIsNotNone(wide.left_link.weight.grad)
        self.assertTrue(torch.isfinite(score))
