"""V101 gradient differs only at eligibility for authentic paired synthetic labels."""
import unittest
import torch

from vm_text_digit_group_twins_v101 import batch
from neural_text_digit_selection_v99 import collate,Model
from train_neural_text_group_twins_v101 import gold_targets,paired_objective,PAIR_WEIGHT


class GroupTwinsTrainerTests(unittest.TestCase):
    def test_shared_base_and_live_counterfactual_eligibility_gradient(self):
        rows=batch(37,1,24)
        x=collate([r["prompt"] for r in rows]);mask=x["num_mask"]
        y=gold_targets(rows,mask)
        z=Model()(**x)
        a,ra=paired_objective(z,y,mask,"active")
        c,rc=paired_objective(z,y,mask,"control")
        self.assertEqual(ra,rc)
        self.assertGreater(ra["paired_slots"],0)
        self.assertAlmostEqual(float(a-c),PAIR_WEIGHT*ra["pair_loss"],places=6)
        heads=[z[k] for k in ("eligible_logits","intent_logits","direct_logits")]
        g,h=[torch.autograd.grad(l,heads,retain_graph=True) for l in (a,c)]
        self.assertFalse(torch.equal(g[0],h[0]))
        self.assertTrue(all(torch.equal(u,v) for u,v in zip(g[1:],h[1:])))


if __name__=="__main__":
    unittest.main()
