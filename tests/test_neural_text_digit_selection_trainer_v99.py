"""V99 trainer validation, exact padding exclusion, and independent head gradients."""
import unittest
import torch

from train_neural_text_digit_selection_v99 import gold_targets,objective


class TextSelectionTrainerTests(unittest.TestCase):
    def test_three_heads_have_gradients_and_padding_has_none(self):
        mask=torch.tensor([[True,True,True,False],[True,True,True,True]])
        rows=[dict(eligible=[True,False,True],intent=0,answer_index=2),
              dict(eligible=[True,True,False,False],intent=1,answer_index=0)]
        targets=gold_targets(rows,mask)
        e=torch.zeros((2,4),requires_grad=True);i=torch.zeros((2,2),requires_grad=True)
        d=torch.zeros((2,4),requires_grad=True)
        out=dict(eligible_logits=e,intent_logits=i,direct_logits=d)
        loss,receipt=objective(out,targets,mask)
        self.assertEqual(receipt["visible_numerals"],7)
        loss.backward()
        self.assertTrue(all(bool(x.grad.abs().sum()>0) for x in (e,i,d)))
        self.assertEqual(float(e.grad[0,3]),0.)
        self.assertEqual(float(d.grad[0,3]),0.)

    def test_excludes_foil_as_gold_and_rejects_non_physical_masks(self):
        row=dict(eligible=[True,True,False],intent=1,answer_index=2)
        with self.assertRaises(ValueError):
            gold_targets([row],torch.tensor([[True,True,True]]))
        with self.assertRaises(ValueError):
            gold_targets([dict(row,answer_index=1)],torch.tensor([[True,False,True,True]]))


if __name__=="__main__":
    unittest.main()
