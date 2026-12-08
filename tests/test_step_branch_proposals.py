import unittest

import numpy as np
import torch

from learned_operation_triplets import OperationTriplets
from neural_first_branch import pack
from step_branch_proposals import propose_at_steps


class StepBranch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.net=OperationTriplets(60,True,True).eval()
        self.rows=[([4,8,2,5,1,7,11,13],[1,4,5],[]),
                   ([3,8,4,11,5,10,3,7],[2,5],[])]
        self.tok=torch.tensor([self.rows[0][0]])
        self.pos=torch.tensor([self.rows[0][1]])
        self.valid=torch.ones_like(self.pos,dtype=torch.bool)

    @torch.no_grad()
    def test_cache_matches_uninterrupted_rollout(self):
        model=self.net
        use=model.planner_context(self.tok,self.pos,self.valid)
        o,l,r,mem=model.rollout_context(use,self.valid,4,capture_steps=(0,1,2))
        prog=pack(o,l,r)[0]
        if any(move[0]==4 for move in prog[:3]):
            # Choose an alternate non-STOP vector while comparing cache vs
            # ordinary continuation with the same forced action.
            model.op.bias[4]=-50.
            o,l,r,mem=model.rollout_context(use,self.valid,4,capture_steps=(0,1,2))
            prog=pack(o,l,r)[0]
        for j in range(3):
            force=torch.tensor([prog[j]])
            uncached=model.rollout_context(use,self.valid,4,first_action=force,resume=mem[j])
            measured=model.rollout_context(use,self.valid,4,first_action=force,resume=mem[j],
                                           cached_first=(o[:,j],l[:,j],r[:,j]))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(measured,uncached,strict=True)))
            self.assertEqual(pack(*measured)[0],prog[j:])

    def test_one_route_only_and_preserved_prefix(self):
        model=self.net
        g,_,out=propose_at_steps(model,self.rows,route=lambda options:np.asarray([1,-1]))
        self.assertEqual(sum(int(out[j][-1].sum()) for j in out),int(out[1][-1][0]))
        for j,(rows,_,_,ok) in out.items():
            for i in range(2):
                if not ok[i]:
                    self.assertEqual(rows[i],g[i])
                else:
                    self.assertEqual(rows[i][:j],g[i][:j])
                    self.assertNotEqual(rows[i][j],g[i][j])
        with self.assertRaises(ValueError):
            propose_at_steps(model,self.rows,route=lambda x:np.array([[0,2],[1,0]]))
