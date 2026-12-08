from unittest import TestCase
import torch
from neural_text_digit_selection_v99 import Model,collate

class TextDigitSelection(TestCase):
    def test_three_heads_use_live_numeric_path_and_physical_mask(self):
        m=Model()
        x=collate(['Mo has 0009 red and 987654321098 blue. Which is more?', 'Ana has 17. Which is smaller?'])
        y=m(**x)
        self.assertEqual(tuple(x['number_digits'].shape),(2,2,12))
        self.assertLess(y['direct_logits'][1,1],-1e8)
        objective=y['eligible_logits'][0].square().sum()+y['direct_logits'][0].square().sum()+y['intent_logits'].square().sum()
        objective.backward()
        for p in (m.eligible[-1].weight,m.direct[-1].weight,m.intent[-1].weight,m.numeric_digit.weight):
            self.assertGreater(float(p.grad.abs().sum()),0.)
