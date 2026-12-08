import unittest

import numpy as np
import torch

from audit_quantized_affine_register import pack4,unpack4
from fit_affine_zero_extension import full_domain,panel
from learned_operation_triplets import OperationTriplets
from train_constant_planner import MENTIONS
from train_neural_affine_register import Register


class ExtendedAffineInferenceTests(unittest.TestCase):
    def test_signed_packed_weight_odd_length(self):
        w=np.asarray([-7,7,0,-5,2],dtype=np.int8).reshape(1,-1)
        self.assertTrue(np.array_equal(w,unpack4(pack4(w),w.shape)))
        with self.assertRaises(ValueError):pack4(np.array([8],dtype=np.int8))

    def test_multiplication_zero_but_no_division_zero(self):
        (x,o,k),y=full_domain()
        self.assertEqual(len(y),3813)
        self.assertTrue(torch.eq(k[o==2],0).sum().eq(31))
        self.assertTrue((k[o==3]>0).all())
        self.assertTrue((y[-31:]==0).all())
        (x,o,k),y,digest=panel(100,32,8)
        reset=((o==2)&(k==0))
        self.assertTrue(reset.sum(1).eq(3).all())
        self.assertTrue((y[reset]==0).all())

    def test_indexed_route_is_inference_only_and_matches_hard(self):
        net=Register(width=16,modulus=31,ring="dual-routed")
        x=torch.tensor([3,1]);o=torch.tensor([[0,2,3,2],[1,3,2,0]]);k=torch.tensor([[2,8,3,0],[0,2,3,8]])
        with self.assertRaises(ValueError):net(x,o,k,"hard-indexed")
        net.eval()
        a=net(x,o,k,"hard-indexed").detach()
        b=net(x,o,k,"hard").detach()
        self.assertTrue(torch.equal(a.argmax(-1),b.argmax(-1)))
        self.assertTrue(torch.allclose(a,b))

    def test_zero_first_operator_bias_keeps_original_path(self):
        net=OperationTriplets(12,True,True).eval()
        t=torch.tensor([[2,6,7,8]])
        p=torch.zeros((1,MENTIONS),dtype=torch.long)
        p[0,:3]=torch.tensor([1,2,3])
        m=torch.zeros_like(p,dtype=torch.bool);m[:,:3]=True
        ctx=net.planner_context(t,p,m)
        a=net.rollout_context(ctx,m,2)
        b=net.rollout_context(ctx,m,2,first_operator_bias=torch.zeros(1,4))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(a,b,strict=True)))
