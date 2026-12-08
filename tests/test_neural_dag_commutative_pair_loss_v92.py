"""V92 exact CE parity, valid-set gradients and future-mask tests."""
import unittest

import torch

from neural_dag_commutative_pair_loss_v92 import pair_nll
from neural_dag_joint_pointers_v90 import joint_pair_loss


class CommutativePairTest(unittest.TestCase):
    def setUp(self):
        self.z=torch.randn(1,2,7,7,requires_grad=True)
        candidate=torch.tensor([[[1,1,1,0,0,0,0],[1,1,1,1,0,0,0]]],dtype=torch.bool)
        self.m=candidate[...,None]&candidate[:,:,None,:]
        self.a=torch.tensor([[0,3]])
        self.b=torch.tensor([[1,3]])

    def test_exact_control_and_canonical_only_parity(self):
        op=torch.tensor([[1,2]])   # subtract, same-ref multiply
        out=dict(joint_logits=self.z,joint_mask=self.m)
        old,_=joint_pair_loss(out,dict(left=self.a,right=self.b))
        active,st=pair_nll(self.z,self.a,self.b,op,self.m)
        self.assertTrue(torch.equal(old,active));self.assertEqual(st["marginalized_pairs"],0)
        self.assertTrue(torch.equal(torch.autograd.grad(old,self.z)[0],torch.autograd.grad(active,self.z)[0]))

    def test_log_probability_union_pushes_both_choices(self):
        op=torch.tensor([[0,2]])
        z=torch.zeros_like(self.z,requires_grad=True)
        active,st=pair_nll(z,self.a,self.b,op,self.m)
        ctrl,_=pair_nll(z,self.a,self.b,op,self.m,marginal=False)
        self.assertEqual(st["marginalized_pairs"],1)
        self.assertAlmostEqual(float(ctrl-active),float(torch.log(torch.tensor(2.)))/2,places=6)
        g=torch.autograd.grad(active,z)[0]
        self.assertLess(g[0,0,0,1],0);self.assertLess(g[0,0,1,0],0)
        self.assertEqual(g[0,0,3,1],0)
        filtered=self.m.clone();filtered[0,0,1,0]=False
        l,st=pair_nll(z,self.a,self.b,op,filtered)
        c,_=pair_nll(z,self.a,self.b,op,filtered,marginal=False)
        self.assertEqual(st["marginalized_pairs"],0);self.assertTrue(torch.equal(l,c))
        invalid=self.m.clone();invalid[0,0,3,0]=True
        with self.assertRaises(ValueError):pair_nll(z,self.a,self.b,op,invalid)
