import unittest
from unittest.mock import patch

import numpy as np
import torch

from learned_latent_register_values import RegisterValueHead,regression
from learned_operation_triplets import OperationTriplets
from train_constant_planner import batch


class LatentRegisterTests(unittest.TestCase):
    def test_detached_control_cannot_change_hidden_and_mask_skips(self):
        h=torch.randn(2,3,4,requires_grad=True)
        net=RegisterValueHead(4)
        pair=(torch.tensor([0,1]),torch.tensor([1,2]))
        good=torch.tensor([[True,False,False],[True,True,True]])
        y=torch.tensor([[2,5,1],[1,0,2]])
        d,n=regression(net,h,pair,good,y,linked=False)
        self.assertEqual(n,1);d.backward();self.assertIsNone(h.grad)
        d,n=regression(net,h,pair,good,y,linked=True)
        d.backward()
        self.assertGreater(float(h.grad[1,2].abs().sum()),0.)
        self.assertEqual(float(h.grad[0].abs().sum()),0.)

    def test_register_value_head_never_runs_at_answer_time(self):
        q,p,v,o,*_=batch([([2,6,7],[1,2],[(2,(0,),(1,))])],np.arange(1))
        model=OperationTriplets(20,True,True,value_head=True).eval()
        with patch.object(model.value_head,"forward",side_effect=AssertionError("not in inference")):
            pred=model(q,p,v,o.shape[1])
            self.assertEqual(len(pred),3)
            diag=model(q,p,v,o.shape[1],with_unit_states=True)
            self.assertEqual(diag[-1][1].shape,(1,o.shape[1],96))
