import unittest
import torch

from learned_operation_triplets import OperationTriplets
from learned_trace_planner import MENTIONS
from train_constant_planner import CORE
from train_operand_kind import kind_loss


class OperandKindTest(unittest.TestCase):
    def test_true_kind_ambiguity_across_literals_and_constants(self):
        op=torch.tensor([[2,1,4]])
        l=torch.zeros(1,3,CORE+3,dtype=torch.bool)
        r=l.clone()
        l[0,0,0]=True
        l[0,0,MENTIONS]=True
        r[0,0,MENTIONS]=True
        l[0,1,CORE]=True
        r[0,1,0]=True
        a=torch.zeros(1,3,4,9)
        a[0,0,2,4]=20.
        a[0,1,1,6]=20.
        self.assertLess(kind_loss(a,op,l,r).item(),1e-5)
        a[0,0,2,4]=0.
        a[0,0,2,1]=20.
        self.assertLess(kind_loss(a,op,l,r).item(),1e-5)

    def test_zero_routing_identical_and_layout_works(self):
        a=OperationTriplets(50,True,True,kind_mode="aux").eval()
        b=OperationTriplets(50,True,True,kind_mode="linked").eval()
        b.load_state_dict(a.state_dict())
        tok=torch.tensor([[2,4,5,6,7]])
        pos=torch.tensor([[1,3]])
        v=torch.ones_like(pos,dtype=torch.bool)
        with torch.no_grad():
            a1=a(tok,pos,v,3,with_cube=True,with_kind=True)
            b1=b(tok,pos,v,3,with_cube=True,with_kind=True)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a1,b1,strict=True)))
        self.assertEqual(a1[-1].shape,(1,3,4,9))
