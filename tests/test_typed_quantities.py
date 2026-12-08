import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.typed_quantities.generate import generate
from learned_operation_triplets import OperationTriplets
from learned_quantity_supervision import loss,prefix_mask
from train_constant_planner import batch
from typed_quantity_corpus import as_tensors,compile_pairs,validate_pair


class TypedQuantityTests(unittest.TestCase):
    def test_generator_reciprocal_pairs_and_separate_depth(self):
        tr=next(generate("train"))
        ho=next(generate("new_structure"))
        a,b=validate_pair(tr)
        self.assertEqual((a["plan"][0][0],b["plan"][0][0]),(2,3))
        self.assertEqual(len(a["plan"]),2)
        self.assertEqual(len(ho["variants"][0]["plan"]),3)
        self.assertNotEqual(a["noun"],ho["variants"][0]["noun"])
        self.assertNotEqual(a["style"],ho["variants"][0]["style"])
        self.assertEqual(len(compile_pairs([tr,ho],[])),4)

    def test_detached_observer_does_not_reach_planner(self):
        x=torch.randn(2,3,96,requires_grad=True)
        z=torch.randn(2,2,96,requires_grad=True)
        d=torch.tensor([[[2,2,2,2]]*3]*2)
        r=torch.zeros((2,3),dtype=torch.long)
        e=torch.zeros((2,2,4),dtype=torch.long)
        t=torch.zeros((2,2),dtype=torch.long)
        v=torch.ones((2,2),dtype=torch.bool)
        net=OperationTriplets(20,True,True,quantity_head=True)
        loss(net,(x,z),v,(d,r,e,t),linked=False).backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(z.grad)
        self.assertGreater(float(net.unit_head.dim.weight.grad.abs().sum()),0)
        loss(net,(x,z),v,(d,r,e,t),linked=True).backward()
        self.assertGreater(float(x.grad.abs().sum()),0)
        self.assertGreater(float(z.grad.abs().sum()),0)

    def test_prefix_credits_reordered_commutative_but_not_early_wrong(self):
        op=torch.tensor([[2,1,4],[3,2,4]])
        left=torch.zeros((2,3,5),dtype=torch.bool)
        right=left.clone()
        left[:,:,0]=True;right[:,:,1]=True
        def idx(x,n):
            return torch.nn.functional.one_hot(torch.tensor(x),n).float()
        p=(idx([[2,1,4],[3,2,4]],5),idx([[1,0,0],[1,0,0]],5),idx([[0,1,0],[0,1,0]],5))
        self.assertEqual(prefix_mask(p,op,left,right).tolist(),[[True,True,False],[False,False,False]])

    def test_answer_path_never_calls_unit_head(self):
        rows=compile_pairs([next(generate("train"))],["<pad>","<unk>","<question>"])
        x,p,m,o,l,r=batch([a for a,b in rows],np.arange(2))
        net=OperationTriplets(32,True,True,quantity_head=True).eval()
        with patch.object(net.unit_head,"forward",side_effect=AssertionError("label observer leaked into inference")):
            out=net(x,p,m,o.shape[1],with_cube=True)
            self.assertEqual(len(out),4)
        out=net(x,p,m,o.shape[1],with_cube=True,with_unit_states=True)
        self.assertEqual(len(out),5)
        self.assertEqual(as_tensors([b for a,b in rows],o.shape[1])[2].shape[:2],o.shape)


if __name__=="__main__":
    unittest.main()
