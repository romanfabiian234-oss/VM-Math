"""Cheap contract tests; no authentic, held or model-training data reads."""

import unittest

import torch

from train_neural_final_action_probe_v55 import ARMS, Model, action_loss, collate, score_row


CASES = [
    dict(prompt="Mia has 9 tiles and 4 bolts. She sees another 4 tiles. How many tiles remain?",
         prefix_value=12, final_number_index=2, operation="sub", prefix_is_left=True,
         expected=8, depth=3),
    dict(prompt="Leo has 8 stamps and 2 pencils. He sees 5 stamps. What is the difference?",
         prefix_value=3, final_number_index=2, operation="sub", prefix_is_left=False,
         expected=2, depth=2),
]


class ProbeTests(unittest.TestCase):
    def test_same_physical_input_budget_and_masked_text(self):
        base,_ = collate(CASES,arm="full",supervised=True)
        for arm in ARMS:
            x,y=collate(CASES,arm=arm,supervised=True)
            for k in ("words","parts","mask","num_pos","num_mask","values","prefix"):
                self.assertTrue(torch.equal(base[k],x[k]),k)
            self.assertEqual(y.tolist(),[[2,1,1],[2,1,0]])
        no_question,_=collate(CASES,arm="no-question")
        no_text,_=collate(CASES,arm="no-text")
        self.assertFalse(bool(no_question["question"].any()))
        self.assertFalse(bool((no_question["lexical"] & base["question"]).any()))
        self.assertFalse(bool(no_text["lexical"].any()))
        self.assertEqual(base["values"][0].tolist(),[9,4,4])

    def test_finite_all_arms_and_no_gold_in_visible_scoring(self):
        for arm in ARMS:
            torch.manual_seed(37)
            model=Model()
            x,y=collate(CASES,arm=arm,supervised=True)
            z,metrics=action_loss(model(**x),y,x["num_mask"])
            self.assertTrue(bool(torch.isfinite(z)))
            z.backward()
            self.assertTrue(all(w.grad is None or torch.isfinite(w.grad).all() for w in model.parameters()))
            self.assertEqual(metrics["subtraction_total"],2)
            raw={k:CASES[0][k] for k in ("prompt","prefix_value")}
            self.assertEqual(score_row(model,raw,arm=arm),score_row(model,CASES[0],arm=arm))

    def test_out_of_bounds_physical_target_is_rejected(self):
        x,y=collate(CASES,arm="full",supervised=True)
        z=Model()(**x)
        bad=y.clone();bad[0,0]=-1
        with self.assertRaises(ValueError):
            action_loss(z,bad,x["num_mask"])


if __name__ == "__main__":
    unittest.main()
