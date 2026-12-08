import unittest
import numpy as np
import torch

from branch_fast_features import measured_proposals
from learned_operation_triplets import OperationTriplets
from neural_first_branch import propose
from train_constant_planner import batch
from train_trajectory_mix import cutoff


class BranchContextAndPrefix(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model=OperationTriplets(65,True,True)
        self.rows=[([4,7,2,3,15,4,3],[1,3],[(0,(0,),(1,)),(2,(30,),(0,))]),
                   ([5,9,10,7,8,16,2],[1,3,5],[(1,(0,),(2,)),(0,(1,),(30,))])]
    def test_shared_encoding_keeps_gated_and_ungated_programs(self):
        self.model.eval()
        old=propose(self.model,self.rows)
        new=measured_proposals(self.model,self.rows,shared=True)
        self.assertEqual(old[:2],new[:2])
        self.assertTrue(np.allclose(old[2],new[2],atol=2e-6))
        self.assertTrue(np.allclose(old[3],new[3],atol=2e-6))
        z=measured_proposals(self.model,self.rows,lambda x:np.zeros(len(x),bool),shared=True)
        self.assertEqual(z[0],z[1])
        self.assertFalse(z[-1].any())

    def test_prefix_changes_training_states_only_after_the_first_action(self):
        tok,p,m,o,l,r=batch(self.rows,np.arange(len(self.rows)))
        teach=(o,l,r,torch.ones(len(o),dtype=torch.long))
        args=(tok,p,m,o.shape[1])
        logits=self.model(*args)[0]
        anchored=self.model(*args,anchored=teach)[0]
        self.assertTrue(torch.equal(logits[:,0],anchored[:,0]))
        self.assertFalse(torch.equal(logits[:,1],anchored[:,1]))
        self.model.eval()
        with self.assertRaisesRegex(ValueError,"only be used in training"):
            self.model(*args,anchored=teach)

    def test_schedule_fades_and_never_anchors_single_action_examples(self):
        o=torch.tensor([[0,4,-100],[0,1,4],[0,0,4]])
        t,p=cutoff(np.random.default_rng(3),1,700,True,o)
        self.assertEqual(t[0].item(),0)
        self.assertGreater(p,0)
        t,p=cutoff(np.random.default_rng(3),650,700,True,o)
        self.assertEqual(t.sum().item(),0)
        self.assertEqual(p,0.)
