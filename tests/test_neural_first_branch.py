import unittest

import torch

from learned_operation_triplets import OperationTriplets
from neural_first_branch import CORE,_proposals,pack,propose,same_reference


class OneBranch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.net=OperationTriplets(50,True,True).eval()

    def test_forced_first_move_changes_the_following_latent_state(self):
        tok=torch.tensor([[4,3,9,8,5,7,11,12]])
        pos=torch.tensor([[1,3,5]])
        visible=torch.tensor([[True,True,True]])
        with torch.no_grad():
            o,l,r=self.net(tok,pos,visible,3)
            main=pack(o,l,r)[0]
            # Use known visible indices; compare recurrent suffix, not first output scores.
            a=torch.tensor([[0,0,1]])
            b=torch.tensor([[2,1,2]])
            x=self.net(tok,pos,visible,3,first_action=a)
            y=self.net(tok,pos,visible,3,first_action=b)
        self.assertTrue(torch.equal(x[0][:,0],y[0][:,0]))
        self.assertFalse(torch.equal(x[0][:,1],y[0][:,1]))
        if main[0][0]<4:
            z=self.net(tok,pos,visible,3,first_action=torch.tensor([main[0]]))
            self.assertTrue(torch.allclose(z[0],o,atol=2e-7,rtol=1e-6))

    def test_proposal_never_adds_commutative_duplicate(self):
        s=torch.full((1,4,CORE,CORE),-1e4)
        s[0,0,0,1]=2.
        s[0,0,1,0]=2.
        s[0,0,2,1]=.5
        op=torch.tensor([[3.,-3.,-3.,-3.,-3.]])
        f,yes=_proposals(op,s,torch.tensor([0]),torch.tensor([1]))
        self.assertTrue(yes[0])
        self.assertEqual(f.tolist(),[[0,2,1]])

    def test_reference_checker_rejects_quickly_stopped_wrong_program(self):
        reference=[(0,(0,),(1,)),(2,(2,),(3,))]
        self.assertTrue(same_reference([(0,1,0),(2,3,2),(4,0,0)],reference))
        self.assertFalse(same_reference([(0,0,1),(4,0,0)],reference))
        self.assertFalse(same_reference([(0,0,1),(2,3,2),(2,0,0)],reference))

    def test_train_cannot_force_and_labels_are_not_passed_to_proposals(self):
        x=[[4,9,3,10,13,5]]
        p=[[1,4]]
        with self.assertRaisesRegex(ValueError,"inference-only"):
            self.net.train()(torch.tensor(x),torch.tensor(p),torch.ones(1,2,dtype=torch.bool),2,
                             first_action=torch.tensor([[0,0,1]]))
        self.net.eval()
        one=propose(self.net,[(x[0],p[0],[])])
        two=propose(self.net,[(x[0],p[0],[(0,(0,),(1,))])])
        self.assertEqual(one[:2],two[:2])
