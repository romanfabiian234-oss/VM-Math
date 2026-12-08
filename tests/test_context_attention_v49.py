import unittest


class ContextAttentionProtocolTests(unittest.TestCase):
    def test_raw_collation_supplies_sentence_ids_to_both_arms(self):
        import torch
        from neural_cross_sentence_attention_v49 import Model,collate

        x=collate(['The desk received 7 chairs. A second count found 4 more. A worker removed 2 chairs. How many chairs were left?'])
        self.assertIn('sentence_ids',x)
        self.assertGreater(torch.unique(x['sentence_ids']).numel(),1)
        for arm in ('global','local'):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(123)
                net=Model(arm)
            with torch.no_grad():
                net.depth.weight.zero_()
                net.depth.bias.copy_(torch.tensor([1.,0.]))
                y=net(**x,dynamic=True);z=net(**x)
            self.assertEqual(y['runtime_steps'],2)
            self.assertEqual(y['actual_feedback_calls'],1)
            self.assertTrue(torch.equal(y['op2'],z['op2']))
