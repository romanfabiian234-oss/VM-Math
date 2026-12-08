"""Trainer-only loss/masking controls; no held or external rows."""
import unittest
import torch

from train_neural_grounded_dag_v79 import objective,schedule


def fixture():
    mask=torch.zeros((2,4,7),dtype=torch.bool)
    for j in range(4):
        mask[:,j,:3+j]=True
    y={k:torch.tensor(v) for k,v in dict(left=[[0,3,-1,-1],[2,0,3,5]],
       right=[[1,2,-1,-1],[2,3,4,1]],operator=[[0,1,-1,-1],[0,1,2,1]],
       stop=[[0,1,-1,-1],[0,0,0,1]]).items()}
    z={k+"_logits":torch.zeros((2,4,n),requires_grad=True) for k,n in
       (("left",7),("right",7),("operator",3),("stop",2))}
    z["candidate_mask"]=mask
    return z,y


class GroundedDagTrainerTests(unittest.TestCase):
    def test_prefix_masks_and_all_heads(self):
        out,y=fixture()
        loss,met=objective(out,y)
        self.assertEqual(met["labeled_actions"],6)
        loss.backward()
        for k in ("left","right","operator","stop"):
            g=out[k+"_logits"].grad
            self.assertTrue(bool(g[0,:2].abs().sum()>0))
            self.assertTrue(bool(g[1].abs().sum()>0))
            self.assertEqual(float(g[0,2:].abs().sum()),0.)
        self.assertEqual(float(out["left_logits"].grad[:,0,3:].abs().sum()),0.)

    def test_future_ref_and_bad_stop_fail_closed(self):
        out,y=fixture()
        y["left"][0,0]=3
        with self.assertRaisesRegex(ValueError,"prior-slot"):
            objective(out,y)
        out,y=fixture()
        y["stop"][0,1]=0
        with self.assertRaisesRegex(ValueError,"last executed"):
            objective(out,y)
        self.assertEqual(schedule(450,terminal=True),[100,200,300,400,450])
        self.assertEqual(schedule(400,terminal=False),[100,200,300,400])


if __name__=="__main__":
    unittest.main()
