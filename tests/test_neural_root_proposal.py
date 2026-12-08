import unittest

import torch

from train_mod31_neural_root_proposal import Proposal,TRAIN,SHIFT,cases,encoding


class NeuralRootProposalTests(unittest.TestCase):
    def test_different_template_lists_and_source_split(self):
        self.assertEqual(set(TRAIN).intersection(SHIFT),set())
        a=cases(10,12,TRAIN,set(),True)
        b=cases(10,12,TRAIN,{s for s,_ in a},False)
        self.assertTrue(all(g for _,g in a))
        self.assertTrue(set(s for s,_ in a).isdisjoint(s for s,_ in b))

    def test_proposer_has_no_root_labels_as_input(self):
        model=Proposal().eval()
        x,y=encoding([("x+1=0",[30]),("(x*x)=4",[2,29])])
        with torch.inference_mode():z=model(x)
        self.assertEqual(z.shape,(2,31))
        self.assertEqual(int(y.sum()),3)
        self.assertTrue(torch.isfinite(z).all())
