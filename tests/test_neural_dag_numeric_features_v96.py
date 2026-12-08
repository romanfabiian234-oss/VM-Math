"""Matched V96 collate/state/STOP checks using only synthetic stories."""
import unittest

import torch

from neural_dag_joint_pointers_v90 import Model as V90
from neural_dag_numeric_features_v96 import (
    FEATURE_WIDTH,Model,choose,collate,joint_pair_loss,targets,visible_values,
)


class NumericDAGTest(unittest.TestCase):
    def setUp(self):
        self.raw=["Ana found 8; then spent 5 and gained 2. How many?",
                  "Lee carried 7 and bought 0. How many?"]

    def test_shapes_rotation_and_query_invariance(self):
        a=collate(self.raw,"active");b=collate(self.raw,"control")
        self.assertTrue(all(torch.equal(u,b[k]) for k,u in a.items() if k!="numeric_features"))
        self.assertEqual(a["numeric_features"].shape,(2,3,FEATURE_WIDTH))
        self.assertFalse(b["numeric_features"][1,2].any())
        for t in self.raw:
            x=visible_values(t,"active");y=visible_values(t,"control")
            self.assertEqual(sorted(x),sorted(y));self.assertNotEqual(x,y)
        self.assertEqual(visible_values(self.raw[0],"control"),
                         visible_values("Ana found 8; then spent 5 and gained 2. What remains?","control"))
        with self.assertRaises(ValueError):collate(["There are 128 apples. How many?"])

    def test_exact_init_gain_gradient_and_actual_stop(self):
        raw=self.raw[:1]
        torch.manual_seed(37);a=Model("active")
        torch.manual_seed(37);b=Model("control")
        torch.manual_seed(37);old=V90("active")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        xa,xb=collate(raw,"active"),collate(raw,"control")
        oa,ob=a(**xa),b(**xb)
        self.assertTrue(all(torch.equal(v,ob[k]) for k,v in oa.items()))
        prior=old(**{k:v for k,v in xa.items() if k!="numeric_features"})
        self.assertTrue(all(torch.equal(v,oa[k]) for k,v in prior.items()))
        y=targets([[dict(op="+",left=("raw",0),right=("raw",1)),
                    dict(op="-",left=("step",0),right=("raw",2))]],xa["num_mask"])
        for m,v in ((a,oa),(b,ob)):
            loss,_=joint_pair_loss(v,y);loss.backward()
            self.assertGreater(m.numeric_gain.grad.abs(),0)
            self.assertFalse(m.numeric_projection.weight.grad.any())
        with torch.no_grad():a.numeric_gain.fill_(1.)
        a.zero_grad();loss,_=joint_pair_loss(a(**xa),y);loss.backward()
        self.assertGreater(a.numeric_projection.weight.grad.abs().sum(),0)
        calls=[]
        def stop(_m,_i,z):
            calls.append(1);return z.new_tensor([[1.,0.] if len(calls)==1 else [0.,1.]])
        h=a.termination.register_forward_hook(stop)
        with torch.inference_mode():z=a(**xa,dynamic=True)
        h.remove()
        self.assertEqual(z["runtime_steps"],2)
        self.assertEqual(len(choose(z,3)["plan"]),2)
        self.assertFalse(z["candidate_mask"][0,0,3:].any())
