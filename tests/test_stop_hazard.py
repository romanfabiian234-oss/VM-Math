import unittest
import numpy as np
import torch

from learned_joint_operands import JointFactor
from learned_stop_hazard import StopHazard,hazard_logodds
from train_constant_planner import batch


class StopHazardTests(unittest.TestCase):
    def test_hazard_is_conditional_and_finite(self):
        z=torch.tensor([[1.,2.,3.],[4.,1.,1.]]).log()
        expected=torch.tensor([[.2,2/3],[2.,1.]]).log()
        h=hazard_logodds(z)
        self.assertTrue(torch.allclose(h[:,:-1],expected))
        self.assertEqual(h[:,2].tolist(),[6.,6.])

    def test_zero_strength_preserves_base_forward_and_gradients_open(self):
        base=JointFactor(20).eval()
        hazard=StopHazard(20,True).eval()
        missing=hazard.load_state_dict(base.state_dict(),strict=False)
        self.assertEqual(set(missing.missing_keys),{"length.weight","length.bias","strength"})
        q,p,m,o,l,r=batch([([2,6,7],[1,2],[(1,(0,),(1,))])],np.arange(1))
        a=base(q,p,m,2,with_joint=True)
        b=hazard(q,p,m,2,with_joint=True,with_length=True)
        self.assertEqual(b[-1].shape,(1,10))
        for x,y in zip(a,b[:-1],strict=True):
            self.assertTrue(torch.equal(x,y))
        b[0][:,:,4].sum().backward()
        self.assertGreater(float(hazard.strength.grad.abs()),0)


if __name__=="__main__":
    unittest.main()
