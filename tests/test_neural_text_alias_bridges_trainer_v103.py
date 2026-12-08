"""V103 alias-only arm invariants and checkpoint scorer without evaluation data."""
from copy import deepcopy
import unittest
import torch

from vm_text_digit_alias_bridges_v103 import batch
from vm_text_digit_group_twins_v101 import batch as original,MARKER
from neural_text_group_lexical_v102 import Model,collate
from train_neural_text_alias_bridges_v103 import verify_arms,score_row,objective,gold_targets


class TextAliasBridgesTrainerTests(unittest.TestCase):
    def test_comparable_arms_and_labels_without_gold_inference(self):
        a,c=[batch(37,1,24,arm=arm) for arm in ("active","control")]
        labels,n=verify_arms(a,c,original(37,1,24),MARKER)
        self.assertEqual((len(labels),n),(24,12))
        torch.manual_seed(37);m=Model("active")
        for rows in (a,c):
            x=collate([r["prompt"] for r in rows],arm="active")
            y=gold_targets(rows,x["num_mask"])
            loss,receipt=objective(m(**x),y,x["num_mask"])
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertEqual(receipt["rows"],24)
            self.assertEqual(score_row(m,rows[0]),score_row(m,{"prompt":rows[0]["prompt"]}))
        bad=deepcopy(a);bad[0]["prompt"]="Changed story "+bad[0]["prompt"]
        with self.assertRaisesRegex(ValueError,"body"):
            verify_arms(bad,c,original(37,1,24),MARKER)


if __name__=="__main__":
    unittest.main()
