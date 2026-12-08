"""V97 checks only the intended optimization labels differ by arm."""
import unittest

import torch

from neural_digit_relation_v97 import Model
from train_neural_digit_relation_v97 import objective,score_row,width_at
from vm_digit_relation_data_v97 import batch


class DigitRelationTrainerTests(unittest.TestCase):
    def test_objectives_and_right_aligned_mask(self):
        prefix=torch.zeros((2,3,3),requires_grad=True)
        final=torch.zeros((2,3),requires_grad=True)
        valid=torch.tensor([[False,True,True],[True,True,True]])
        y=torch.tensor([[-1,1,0],[1,2,2]])
        output=dict(prefix_logits=prefix,logits=final,valid_mask=valid)
        active,a=objective(output,y,"active")
        control,b=objective(output,y,"control")
        self.assertEqual(a,b)
        self.assertEqual(a["valid_steps"],5)
        g=torch.autograd.grad(active,prefix,retain_graph=True)[0]
        self.assertEqual(float(g[0,0].abs().sum()),0.)
        self.assertTrue(bool(g[:,1].abs().sum()>0))
        self.assertIsNone(torch.autograd.grad(control,prefix,allow_unused=True,retain_graph=True)[0])
        self.assertTrue(bool(torch.autograd.grad(control,final)[0].abs().sum()>0))

    def test_scratch_same_visible_data_all_training_widths(self):
        self.assertEqual([width_at(i) for i in range(1,8)],[1,2,3,1,2,3,1])
        for step in (1,2,3):
            pair=batch(37,step,width_at(step),36)
            self.assertEqual(pair,batch(37,step,width_at(step),36))
            self.assertEqual(torch.tensor(pair[2])[:,-1].bincount().tolist(),[12,12,12])
        m=Model()
        row={"left":[0,3],"right":[1,0]}
        self.assertEqual(score_row(m,row),score_row(m,dict(row,label=2)))
        with self.assertRaisesRegex(ValueError,"digit"):
            score_row(m,{"left":[10],"right":[0]})


if __name__=="__main__":
    unittest.main()
