"""Matched topology supervision only; no dataset, models or held assets."""
import unittest

import torch

from neural_dag_order_loss_v81 import HEADS,order_loss,prepare_variants
from vm_dag_topological_targets_v81 import equivalent_paths


def node(op,left,right):
    return dict(op=op,left=left,right=right)


class DagOrderTest(unittest.TestCase):
    def setUp(self):
        self.raw=torch.tensor([[True]*4,[True]*4])
        self.chain=[node("+",("raw",0),("raw",1)),node("-",("step",0),("raw",2))]
        self.dag=[node("+",("raw",0),("raw",1)),node("*",("raw",2),("raw",3)),
                  node("+",("step",0),("step",1))]
        self.candidates=torch.cat((self.raw[:,None].expand(-1,4,-1),
            (torch.arange(4)[None,:]<torch.arange(4)[:,None])[None].expand(2,-1,-1)),dim=-1)
        self.z={k+"_logits":torch.randn(2,4,n,requires_grad=True) for k,n in zip(HEADS,(8,8,3,2))}
        self.z["candidate_mask"]=self.candidates

    def test_singleton_values_and_gradients_bitwise_identical(self):
        x=prepare_variants([self.chain,self.chain],self.raw)
        a,_=order_loss(self.z,x,mode="authored")
        b,_=order_loss(self.z,x,mode="marginal")
        self.assertTrue(torch.equal(a,b))
        fields=tuple(self.z[k+"_logits"] for k in HEADS)
        self.assertTrue(all(torch.equal(u,v) for u,v in zip(torch.autograd.grad(a,fields),
                                                           torch.autograd.grad(b,fields))))

    def test_mixed_depth_marginal_finite_and_real_gradient(self):
        x=prepare_variants([self.chain,equivalent_paths(self.dag)],self.raw)
        a,m=order_loss(self.z,x,mode="authored")
        b,n=order_loss(self.z,x,mode="marginal")
        self.assertEqual(n["labeled_actions"],5);self.assertEqual(n["variants"],3)
        self.assertEqual(n["ambiguous_rows"],1);self.assertTrue(torch.isfinite(b))
        fields=tuple(self.z[k+"_logits"] for k in HEADS)
        ga=torch.autograd.grad(a,fields);gb=torch.autograd.grad(b,fields)
        for u,v in zip(ga,gb):
            torch.testing.assert_close(u[0],v[0])
        self.assertTrue(any(not torch.equal(u[1],v[1]) for u,v in zip(ga,gb)))
        hacked={**x,"left":x["left"].clone()};hacked["left"][1,1,0]=4
        with self.assertRaises(ValueError):
            order_loss(self.z,hacked,mode="marginal")
