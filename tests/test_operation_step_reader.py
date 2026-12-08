import unittest

import numpy as np
import torch

from learned_operation_triplets import OperationTriplets,triplet_loss
from train_constant_planner import batch


class OperatorStepMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(437)
        self.base=OperationTriplets(42,True,True).eval()
        self.static=OperationTriplets(42,True,True,step_reading="static").eval()
        self.static.load_state_dict(self.base.state_dict(),strict=False)
        self.dynamic=OperationTriplets(42,True,True,step_reading="dynamic").eval()
        self.dynamic.load_state_dict(self.static.state_dict())
        samples=[([2,6,7,8],[1,3],[(0,(0,),(1,)),(2,(30,),(0,))]),
                 ([2,9,11],[1,2],[(1,(1,),(0,))])]
        self.q,self.p,self.m,self.o,self.l,self.r=batch(samples,np.arange(2))

    def invoke(self, net):
        return net(self.q,self.p,self.m,self.o.shape[1],with_cube=True)

    def test_zero_residual_preserves_base_exactly(self):
        for a,b,c in zip(self.invoke(self.base),self.invoke(self.static),self.invoke(self.dynamic),strict=True):
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(torch.equal(a,c))

    def test_no_new_information_at_first_step_but_diverges_later(self):
        for net in (self.static,self.dynamic):
            with torch.no_grad():
                net.step_read_gain.fill_(.8)
        a,b=self.invoke(self.static),self.invoke(self.dynamic)
        for x,y in zip(a,b,strict=True):
            self.assertTrue(torch.equal(x[:,0],y[:,0]))
        self.assertFalse(torch.allclose(a[0][:,1:],b[0][:,1:]))

    def test_text_memory_gets_training_gradient(self):
        self.dynamic.train()
        with torch.no_grad():
            self.dynamic.step_read_gain.fill_(.25)
        op,_,_,cube=self.invoke(self.dynamic)
        triplet_loss(op,cube,self.o,self.l,self.r).backward()
        for layer in (self.dynamic.step_query,self.dynamic.step_key,self.dynamic.step_value):
            self.assertGreater(float(layer.weight.grad.abs().sum()),0)


if __name__=="__main__":
    unittest.main()
