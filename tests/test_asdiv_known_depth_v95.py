from unittest import TestCase
import torch
from audit_asdiv_known_depth_v95 import as_known

class KnownDepth(TestCase):
    def test_never_changes_pointer_or_operator_prefix(self):
        all_steps={k:torch.arange(16).reshape(1,4,4).float() for k in ('left_logits','right_logits','operator_logits')}
        orig=torch.ones((1,4,2));all_steps['stop_logits']=orig
        got=as_known(all_steps)
        self.assertEqual(got['runtime_steps'],2)
        self.assertEqual(got['stop_logits'].argmax(-1).tolist(),[[0,1]])
        self.assertTrue(torch.equal(orig,torch.ones_like(orig)))
        for k in ('left_logits','right_logits','operator_logits'):
            self.assertTrue(torch.equal(got[k],all_steps[k][:,:2]))
