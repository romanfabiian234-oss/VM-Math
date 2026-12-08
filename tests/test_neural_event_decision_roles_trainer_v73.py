"""Focused V73 role-supervision controls on invented raw stories."""

import unittest

import numpy as np
import torch

from neural_event_decision_roles_v73 import Model,collate,event_role_loss
from train_neural_event_decision_roles_v73 import BATCH,ROLE_WEIGHT,action_loss,draw_rows,score_row,verified_roles


def samples():
    return [dict(prompt="A cart has 20 boxes and gets 5. It keeps 6, declines 7, and plans 8. Which amount applies?",
                 prefix_value=25,final_number_index=2+k,operation="add",prefix_is_left=True,
                 depth=2,event_roles=[-1,-1,0,1,2],goal_role=k) for k in range(3)]


class EventDecisionTrainerTests(unittest.TestCase):
    def test_verified_roles_can_be_nonaccepted_and_never_enter_inference(self):
        rows=samples(); x,y=collate(rows,arm="full",supervised=True)
        self.assertEqual(verified_roles(rows,x["num_mask"],y).tolist(),[[-1,-1,0,1,2]]*3)
        self.assertNotIn("event_roles",x)
        self.assertNotIn("goal_role",x)
        m=Model("active")
        raw={k:rows[1][k] for k in ("prompt","prefix_value")}
        self.assertEqual(score_row(m,raw),score_row(m,rows[1]))
        self.assertIn("pointer_logits",score_row(m,raw)["scores"])
        self.assertIn("event_role_logits",score_row(m,raw)["scores"])
        rows[1]["goal_role"]=0
        with self.assertRaisesRegex(ValueError,"requested goal role"):
            verified_roles(rows,x["num_mask"],y)

    def test_live_role_gradient_only_active_and_v55_draws(self):
        for seed in (37,83):
            for j in (1,650):
                expect=np.random.default_rng(np.random.SeedSequence([552111,seed,j])).integers(0,429,BATCH)
                self.assertTrue(np.array_equal(draw_rows(seed,j,429),expect))
        rows=samples();x,y=collate(rows,arm="full",supervised=True)
        roles=verified_roles(rows,x["num_mask"],y)
        seen=[]
        for arm in ("active","detached"):
            torch.manual_seed(37);m=Model(arm);z=m(**x)
            ordinary,_=action_loss(z,y,x["num_mask"])
            a,stats=event_role_loss(z,roles,num_mask=x["num_mask"],arm=arm)
            g=torch.autograd.grad(ROLE_WEIGHT*a,z["event_role_logits"],retain_graph=True)[0]
            seen.append((float(ordinary),float(a),stats,g))
        self.assertEqual(seen[0][:3],seen[1][:3])
        self.assertTrue(torch.isfinite(seen[0][3]).all() and bool(seen[0][3].abs().sum()>0))
        self.assertFalse(bool(seen[1][3].abs().sum()>0))
        self.assertFalse(bool(seen[0][3][:,:2].abs().sum()>0))


if __name__=="__main__":
    unittest.main()
