"""V100 shapes and gradients under the identical V99 objective."""
import unittest
import torch

from neural_text_digit_selection_v99 import Model as V99,collate
from neural_text_digit_attention_v100 import Model
from train_neural_text_digit_attention_v100 import gold_targets,objective,score_row

TEXT="Team Alder logged 4 meters and 6 meters. Team Birch logged 1 meter. What is the smallest reading for Team Alder?"
ROW=dict(prompt=TEXT,eligible=[True,True,False],intent=0,answer_index=0)


class TextDigitAttentionTrainerTests(unittest.TestCase):
    def test_shared_scratch_heads_and_nonzero_eligibility_path(self):
        x=collate([TEXT]); y=gold_targets([ROW],x["num_mask"])
        torch.manual_seed(37); base=V99()
        baseline=base(**x)
        prev=None
        for arm in ("active","control"):
            torch.manual_seed(37); m=Model(arm)
            z=m(**x)
            self.assertTrue(all(torch.equal(z[k],v) for k,v in baseline.items()))
            if prev is not None:
                self.assertTrue(all(torch.equal(v,prev[k]) for k,v in m.state_dict().items()))
            prev=m.state_dict()
            loss,r=objective(z,y,x["num_mask"])
            self.assertEqual(r["visible_numerals"],3)
            loss.backward()
            extra=[p.grad for k,p in m.named_parameters() if k not in base.state_dict()]
            self.assertTrue(any(t is not None and bool(t.abs().sum()>0) for t in extra))
            self.assertEqual(score_row(m,{"prompt":TEXT}),score_row(m,ROW))


if __name__=="__main__":
    unittest.main()
