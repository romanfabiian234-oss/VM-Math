"""Focused contracts for the V61 trainer, without any authentic or held inputs."""

import unittest

import numpy as np
import torch

from neural_paired_final_goal_v61 import Model,collate,paired_pointer_loss,validate_twins
from train_neural_paired_final_goal_v61 import BATCH,TWIN_MARGIN,TWIN_WEIGHT,action_loss,draw_rows


def twin(question, slot):
    body="A counter reads 12, with a red marker 4 and a blue marker 8."
    return dict(body=body,prompt=f"{body} {question}",prefix_value=12,depth=2,
                final_number_index=slot,operation="sub",prefix_is_left=True)


class TrainerTests(unittest.TestCase):
    def test_authentic_draw_stays_exact_v55(self):
        for seed in (37,83):
            for j in (1,209,650):
                expected=np.random.default_rng(np.random.SeedSequence([552111,seed,j])).integers(0,429,BATCH)
                self.assertTrue(np.array_equal(draw_rows(seed,j,429),expected))

    def test_supervised_gradient_is_identical_without_rank_and_twins_rank_only_pointer(self):
        rows=[twin("How many remain after removing the red marker?",1),
              twin("How many remain after removing the blue marker?",2)]
        self.assertEqual(validate_twins(rows),[(0,1)])
        x,y=collate(rows,arm="full",supervised=True)
        outputs=[]
        for arm in ("active","detached"):
            torch.manual_seed(37); m=Model(arm); z=m(**x)
            conv,_=action_loss(z,y,x["num_mask"])
            extra,metrics=paired_pointer_loss(z,y[:,0],x["num_mask"],
                                             weight=TWIN_WEIGHT,margin=TWIN_MARGIN,arm=arm)
            dep=torch.autograd.grad(extra,z["pointer_logits"],retain_graph=True)[0]
            outputs.append((z,conv.detach(),extra.detach(),dep,metrics))
        a,b=outputs
        self.assertTrue(all(torch.equal(a[0][k],b[0][k]) for k in a[0]))
        self.assertTrue(torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]))
        self.assertEqual(a[4],b[4])
        self.assertTrue(torch.isfinite(a[3]).all() and bool(a[3].abs().sum()>0))
        self.assertFalse(bool(b[3].abs().sum()>0))


if __name__=="__main__":
    unittest.main()
