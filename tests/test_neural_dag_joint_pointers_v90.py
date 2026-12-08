"""Synthetic V90 pair interaction and actual joint decode checks."""
import unittest

import torch

from neural_dag_joint_pointers_v90 import Model,choose,collate,joint_pair_loss,targets


def cross_odds(x):
    return x[...,0,0]+x[...,1,1]-x[...,0,1]-x[...,1,0]


class JointDAGTest(unittest.TestCase):
    def setUp(self):
        self.raw=collate(["Ana has 8. She found 5 and spent 2. How many remain?"])

    def test_zero_gain_exact_and_nonseparable_only_active(self):
        torch.manual_seed(19);a=Model("active")
        torch.manual_seed(19);b=Model("control")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        z,q=a(**self.raw),b(**self.raw)
        self.assertTrue(all(torch.equal(v,q[k]) for k,v in z.items()))
        y=targets([[dict(op="+",left=("raw",0),right=("raw",0)),
                    dict(op="-",left=("step",0),right=("raw",2))]],self.raw["num_mask"])
        for m,o in ((a,z),(b,q)):
            loss,_=joint_pair_loss(o,y);loss.backward()
            self.assertGreater(m.pair_gain.grad.abs(),0)
            self.assertFalse(m.pair_l.weight.grad.any())
        with torch.no_grad():a.pair_gain.fill_(1.);b.pair_gain.fill_(1.)
        a.zero_grad();b.zero_grad()
        x,yhat=a(**self.raw),b(**self.raw)
        self.assertGreater(cross_odds(x["joint_logits"][0,0]).abs(),1e-7)
        self.assertLess(cross_odds(yhat["joint_logits"][0,0]).abs(),1e-6)
        for m,o in ((a,x),(b,yhat)):
            loss,_=joint_pair_loss(o,y);loss.backward()
            self.assertGreater(m.pair_l.weight.grad.abs().sum(),0)

    def test_actual_joint_selection_future_mask_and_dynamic_halt(self):
        m=Model();calls=[]
        def stop(_m,_inp,out):
            calls.append(1);return out.new_tensor([[1.,0.] if len(calls)==1 else [0.,1.]])
        h=m.termination.register_forward_hook(stop)
        with torch.inference_mode():o=m(**self.raw,dynamic=True)
        h.remove()
        self.assertEqual(o["runtime_steps"],2)
        z=o["joint_logits"].clone()
        z[0,0,0,0]=50.;z[0,1,3,3]=50.
        r=choose({**o,"joint_logits":z},3)
        self.assertEqual(r["plan"][0]["left"],("raw",0))
        self.assertEqual(r["plan"][0]["right"],("raw",0))
        self.assertEqual(r["plan"][1]["left"],("step",0))
        self.assertEqual(r["plan"][1]["right"],("step",0))
        bad=o["joint_mask"].clone();bad[0,0,3,0]=True
        self.assertEqual(choose({**o,"joint_mask":bad},3)["reason"],"inconsistent_joint_availability")
