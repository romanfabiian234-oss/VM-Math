from unittest import TestCase
import torch
from neural_dag_counterfactual_margin_v87 import counterfactual_pointer_margin

class Counterfactual(TestCase):
    def test_two_directions_are_required(self):
        a=torch.zeros((2,2,7),requires_grad=True)
        labels={'left':torch.tensor([[0,2],[1,2]]),'right':torch.tensor([[2,3],[2,4]])}
        logits={'left_logits':a,'right_logits':a,'candidate_mask':torch.ones_like(a,dtype=torch.bool)}
        pairs=torch.tensor([[0,1]])
        loss,count=counterfactual_pointer_margin(logits,labels,pairs)
        loss.backward()
        self.assertEqual(count,2)  # only raw swap: previous slots excluded
        self.assertLess(a.grad[0,0,0],0)
        self.assertGreater(a.grad[0,0,1],0)
        self.assertLess(a.grad[1,0,1],0)
        self.assertGreater(a.grad[1,0,0],0)
        self.assertTrue((a.grad[:,1,:]==0).all())
    def test_repeated_pair_or_hidden_candidate_fails_closed(self):
        x=torch.zeros((2,1,6),requires_grad=True); z={'left_logits':x,'right_logits':x,'candidate_mask':torch.ones_like(x,dtype=torch.bool)}
        labels={'left':torch.tensor([[0],[1]]),'right':torch.tensor([[0],[0]])}
        self.assertRaises(ValueError,counterfactual_pointer_margin,z,labels,torch.tensor([[0,1],[0,1]]))
        z['candidate_mask'][0,0,1]=False
        self.assertRaises(ValueError,counterfactual_pointer_margin,z,labels,torch.tensor([[0,1]]))
        loss,num=counterfactual_pointer_margin(z,labels,torch.empty((0,2),dtype=torch.long))
        self.assertEqual((float(loss.detach()),num),(0.0,0))
