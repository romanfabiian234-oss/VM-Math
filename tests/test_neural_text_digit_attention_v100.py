from unittest import TestCase
import torch
from neural_text_digit_attention_v100 import Model,collate
from neural_text_digit_selection_v99 import Model as Base

class AttentionBinding(TestCase):
    def test_matched_initial_logits_and_eligibility_specific_gradient(self):
        x=collate(['Red bins held 2, then 17. Which red bin is largest?', 'A tray holds 7. Which tray is smallest?'])
        torch.manual_seed(37); base=Base()(**x)
        for arm in ('active','control'):
            torch.manual_seed(37);m=Model(arm);p=m(**x)
            for k in ('eligible_logits','direct_logits','intent_logits'):
                self.assertTrue(torch.equal(p[k],base[k]))
            weights=p['eligibility_attention_weights']
            self.assertEqual(torch.equal(weights[0,0],weights[0,1]),arm=='control')
            self.assertTrue((weights[1,1]==0).all())
            p['eligible_logits'][x['num_mask']].sum().backward()
            self.assertGreater(float(m.attn_gain.grad.abs()),0.)
            m.zero_grad(set_to_none=True);m.attn_gain.data.fill_(1.0)
            y=m(**x)
            self.assertTrue(torch.equal(y['direct_logits'],base['direct_logits']))
            y['eligible_logits'][x['num_mask']].sum().backward()
            for layer in (m.attn_key,m.attn_query,m.attn_value,m.attn_out):
                self.assertGreater(float(layer.weight.grad.abs().sum()),0.)
