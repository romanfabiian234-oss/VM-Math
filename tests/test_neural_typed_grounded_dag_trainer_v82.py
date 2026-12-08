"""Focused V82 matched type-supervision and public-mask tests."""
import unittest
import torch

from neural_typed_grounded_dag_v82 import Model,collate,targets,reference_type_targets
from train_neural_typed_grounded_dag_v82 import matched_loss,score_row

TEXT="The count starts at 8. Add another 5. Then double with the factor 2. How many?"
P=[dict(op="+",left=("raw",0),right=("raw",1)),
   dict(op="*",left=("step",0),right=("raw",2))]


class TypedGroundedDagTrainerTests(unittest.TestCase):
    def test_both_reference_heads_receive_gradient_with_same_initial_state(self):
        x=collate([TEXT])
        y=targets([P],x["num_mask"],allow_same_ref=True)
        t=reference_type_targets(y,x["num_mask"])
        self.assertEqual(t["left"].tolist(),[[0,1,-1,-1]])
        self.assertEqual(t["right"].tolist(),[[0,0,-1,-1]])
        self.assertNotIn("left_type",x)
        states=[]
        for a in ("active","detached"):
            torch.manual_seed(37)
            m=Model(a,allow_same_ref=True)
            z=m(**x)
            loss,r=matched_loss(z,y,x["num_mask"])
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertGreater(r["type_ce"],0.0)
            g=torch.autograd.grad(loss,[z["left_type_logits"],z["right_type_logits"]])
            self.assertTrue(all(bool(t[:,1].abs().sum()>0) for t in g))
            self.assertTrue(all(float(t[:,2:].abs().sum())==0. for t in g))
            states.append(m.state_dict())
            self.assertIn("path",score_row(m,{"prompt":TEXT}))
        self.assertTrue(all(torch.equal(v,states[1][k]) for k,v in states[0].items()))


if __name__=="__main__":
    unittest.main()
