import unittest
import numpy as np
import torch

from learned_operation_triplets import OperationTriplets,triplet_loss
from train_constant_planner import batch


class TripletModel(unittest.TestCase):
    def test_same_initial_predictions_and_supervised_candidate_gradients(self):
        model=OperationTriplets(20,True,True).eval()
        control=OperationTriplets(20,True,False).eval()
        control.load_state_dict(model.state_dict())
        q,p,m,o,l,r=batch([([2,6,7],[1,2],[(1,(0,),(1,))])],np.arange(1))
        a=model(q,p,m,2,with_joint=True,with_cube=True)
        b=control(q,p,m,2,with_joint=True,with_cube=True)
        for x,y in zip(a,b,strict=True):
            self.assertTrue(torch.equal(x,y))
        n=a[3].shape[-1]
        best=a[3].flatten(-2).argmax(-1)
        self.assertTrue(torch.equal(best//n,a[1].argmax(-1)))
        self.assertTrue(torch.equal(best%n,a[2].argmax(-1)))
        loss=triplet_loss(a[0],a[4],o,l,r)
        loss.backward()
        self.assertGreater(float(model.right_link.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.reconcile.grad.abs()),0)


if __name__=="__main__":
    unittest.main()
