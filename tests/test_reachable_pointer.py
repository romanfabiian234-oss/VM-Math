import unittest
from fractions import Fraction

import torch

from audit_reachable_supervision import role
from learned_plan_reordering import row_loss
from learn_reachable_pointer import row_loss_weighted
from train_constant_planner import CORE,batch


class ReachableTargetsTest(unittest.TestCase):
    def test_stale_slot_can_match_pointer_but_hold_wrong_value(self):
        ref=[(0,(0,),(1,)),(2,(CORE,),(2,))]
        t=[(1,0,1),(2,CORE,2),(4,0,0)]
        out,halt,prefix,_=role(t,ref,list(map(Fraction,[4,1,3])),[],list(map(Fraction,[5,15])))
        self.assertTrue(out[0][1]);self.assertIn("uses_register",out[1][0])
        self.assertFalse(out[1][1]);self.assertTrue(out[1][2])
        self.assertFalse(halt);self.assertFalse(prefix)

    def test_weighted_control_exact_and_keeps_off_path_ops(self):
        c=([2,3,4,5],[1,2,3],[(0,(0,),(1,)),(2,(CORE,),(2,))])
        *_,o,l,r=batch([c],[0])
        torch.manual_seed(37)
        z=torch.randn(1,3,5,requires_grad=True)
        s=torch.randn(1,3,4,CORE+3,CORE+3,requires_grad=True)
        stale=torch.tensor([[False,True,False]])
        control=row_loss_weighted(z,s,(o,l,r),stale,1.)
        reference=row_loss(z,s,(o,l,r)).mean()
        self.assertEqual(float(control),float(reference))
        a,b=torch.autograd.grad(control,(z,s),retain_graph=True)
        other=row_loss_weighted(z,s,(o,l,r),stale,.15)
        c,d=torch.autograd.grad(other,(z,s))
        self.assertTrue(torch.equal(a,c))
        self.assertTrue(torch.equal(b[:,0],d[:,0]))
        self.assertTrue(torch.allclose(.15*b[:,1],d[:,1],atol=1e-7))
