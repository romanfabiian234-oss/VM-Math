"""Matched V58 model smoke using only original synthetic text."""
import unittest

import torch

from neural_final_action_local_v58 import Model,collate
from train_neural_final_action_probe_v55 import Model as V57


class LocalReadoutTest(unittest.TestCase):
    def test_equivariance_only_of_added_candidate_component(self):
        torch.manual_seed(22)
        m=Model()
        x=torch.randn(1,9,16)
        ptr=torch.tensor([[1,5,7,0]])
        mask=torch.tensor([[True,True,True,False]])
        uses=torch.ones(1,9,dtype=torch.bool)
        sentence=torch.tensor([[0,0,0,0,1,1,2,2,2]])
        pi=torch.tensor([2,3,0,1])
        for arm in ("local","global"):
            a=m.local_readout(x,ptr,mask,uses,sentence,arm)
            b=m.local_readout(x,ptr[:,pi],mask[:,pi],uses,sentence,arm)
            torch.testing.assert_close(a[:,pi],b)
            self.assertFalse(a[:,3].any())
        local=m.local_readout(x,ptr,mask,uses,sentence,"local")
        glob=m.local_readout(x,ptr,mask,uses,sentence,"global")
        self.assertFalse(torch.equal(local[:,0],local[:,1]))
        self.assertTrue(torch.equal(glob[:,0],glob[:,1]))

    def test_active_gradients_matched_init_and_parity(self):
        row=dict(prompt="Jo found 8 hats. Jamie charged 3 tickets. How many now?",prefix_value=24)
        d,_=collate([row])
        torch.manual_seed(37); a=Model("local")
        torch.manual_seed(37); b=Model("global")
        torch.manual_seed(37); no=Model(lexical_weight=0.)
        torch.manual_seed(37); base=V57()
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        expected=base(**{k:v for k,v in d.items() if k!="sentence_ids"})
        self.assertTrue(all(torch.equal(v,expected[k]) for k,v in no(**d).items()))
        for m in (a,b):
            output=m(**d);output["operation_logits"].square().sum().backward()
            self.assertGreater(m.local_readout.project.weight.grad.abs().sum(),0)
