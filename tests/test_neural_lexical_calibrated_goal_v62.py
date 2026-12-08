"""Focused V62 parity, visibility, and both-arm gradient checks."""
import unittest

import torch
from torch.nn import functional as F

from neural_final_action_local_v58 import Model as V58
from neural_lexical_calibrated_goal_v62 import Model,collate,overlap_features


class LexicalCalibrationTest(unittest.TestCase):
    def test_raw_features_and_ablation_visibility(self):
        row=dict(prompt="Dr Mira sorted 4 apples. Mr Jo stacked 8 hats. How many apples for Dr Mira?",
                 prefix_value=9,final_number_index=0,operation="add",prefix_is_left=True,depth=2)
        a=overlap_features(row["prompt"])
        self.assertEqual(a[0][0],2)
        self.assertEqual(a[1],(0.,0.))
        batch,_=collate([row],arm="no-question",supervised=True)
        self.assertFalse(batch["lexical_overlap"].any())

    def test_identical_init_parity_real_gradients_and_intervention(self):
        row=dict(prompt="Ana sorted 4 apples. Bo stacked 8 hats. How many apples for Ana?",
                 prefix_value=9)
        batch,_=collate([row])
        seed=37
        torch.manual_seed(seed);a=Model("active")
        torch.manual_seed(seed);b=Model("detached")
        torch.manual_seed(seed);base=V58("local")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        expected=base(**{k:v for k,v in batch.items() if k!="lexical_overlap"})
        for m in (a,b):
            real=m(**batch)
            self.assertTrue(all(torch.equal(v,expected[k]) for k,v in real.items()))
            F.cross_entropy(real["pointer_logits"],torch.tensor([0])).backward()
            self.assertGreater(m.overlap_projection.weight.grad.abs().sum(),0)
            with torch.no_grad():
                m.overlap_projection.weight.fill_(.5)
        self.assertFalse(torch.equal(a(**batch)["pointer_logits"],b(**batch)["pointer_logits"]))
