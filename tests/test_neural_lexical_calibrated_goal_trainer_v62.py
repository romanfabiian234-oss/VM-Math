"""V62 trainer contracts on artificial rows; no held/official files read."""

import unittest

import numpy as np
import torch

from neural_final_action_local_v58 import Model as Local,collate as local_collate
from neural_lexical_calibrated_goal_v62 import Model,collate
from train_neural_lexical_calibrated_goal_v62 import BATCH,action_loss,draw_rows,overlap_receipt


class ContractTests(unittest.TestCase):
    def test_fixed_schedule_is_v55(self):
        for seed in (37,83):
            for step in (1,57,650):
                v55=np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,429,BATCH)
                self.assertTrue(np.array_equal(draw_rows(seed,step,429),v55))

    def test_initialized_model_parity_and_positive_gradient_in_both_arms(self):
        rows=[dict(prompt="The orchard lists 9 apricots. The workshop lists 4 bolts. How many apricots remain?",
                   prefix_value=30,final_number_index=0,operation="sub",prefix_is_left=True,depth=2)]
        raw,_=local_collate(rows,arm="full")
        x,y=collate(rows,arm="full",supervised=True)
        self.assertTrue(all(torch.equal(raw[k],x[k]) for k in raw))
        self.assertTrue(x["lexical_overlap"][0,0,1]>x["lexical_overlap"][0,1,1])
        self.assertEqual(overlap_receipt(x,y)["gold_unique_positive_max"],1)
        torch.manual_seed(37); base=Local("local")(**raw)
        initial=[]
        for arm in ("active","detached"):
            torch.manual_seed(37);m=Model(arm);o=m(**x)
            self.assertTrue(all(torch.equal(o[k],base[k]) for k in base))
            initial.append(tuple(v.detach().clone() for v in m.state_dict().values()))
            loss,_=action_loss(o,y,x["num_mask"]);loss.backward()
            grad=m.overlap_projection.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and bool(grad.abs().sum()>0))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(*initial,strict=True)))


if __name__=="__main__":
    unittest.main()
