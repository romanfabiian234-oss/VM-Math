from unittest import TestCase
import torch
from neural_text_group_pair_loss_v101 import paired_binding_loss
from vm_text_digit_group_twins_v101 import audit

class GroupTwins(TestCase):
    def test_train_audit_has_complementary_scopes(self):
        for seed in (37,83):
            out=audit(seed)
            self.assertEqual((out['rows'],out['pairs'],out['domains']),(576,288,8))
    def test_opposing_labels_both_receive_the_right_gradient(self):
        x=torch.zeros((2,3),requires_grad=True);valid=torch.tensor([[True,True,False],[True,True,False]])
        mask=torch.tensor([[True,False,False],[False,True,False]])
        loss,n=paired_binding_loss(x,mask,valid)
        loss.backward()
        self.assertEqual(n,2)
        self.assertEqual(x.grad.sign().tolist(),[[-1.0,1.0,0.0],[1.0,-1.0,0.0]])
        with self.assertRaises(ValueError):paired_binding_loss(x,torch.zeros_like(mask),valid)
