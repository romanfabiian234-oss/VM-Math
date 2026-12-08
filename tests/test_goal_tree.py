import unittest

import torch

from learned_goal_tree import GoalTree,batch_inputs,batch_targets,loss,prefix,tree_match,unroll


class GoalTreeTest(unittest.TestCase):
    def test_fixed_budget_and_input_only_greedy(self):
        x,p,m=batch_inputs([([2,3,4,5],[1,2,3]),([2,3,4],[1,2])])
        for route in ("previous","parent"):
            model=GoalTree(10,route,d=16).eval()
            with torch.no_grad():
                model.operator.bias.copy_(torch.tensor([100.,0.,0.,0.,-100.]))
            for case,numbers in zip(model.free(x,p,m),(3,2),strict=True):
                self.assertEqual(len(case),17)
                self.assertTrue(all(pointer is None or 0<=pointer<numbers for op,pointer in case))
                program,t=unroll(case)
                self.assertEqual(len(program),10)
                self.assertEqual(t[1],0)

    def test_soft_repeat_only_changes_a_tied_familiar_pointer(self):
        x,p,m=batch_inputs([([2,3,4],[1,2])])
        n=GoalTree(6,"previous",16).eval()
        with torch.no_grad():
            for t in n.parameters(): t.zero_()
            n.operator.bias[4]=1.
        a=n.free(x,p,m)[0]
        b=n.free(x,p,m,repeat_penalty=.75)[0]
        self.assertEqual(a,[(0,None),(4,0),(4,0)])
        self.assertEqual(b,[(0,None),(4,0),(4,1)])
        self.assertEqual(n.free(x,p,m,repeat_penalty=0.)[0],a)

    def test_same_root_scores_and_parameter_shapes(self):
        x,p,m=batch_inputs([([2,3,4,5],[1,2,3])])
        t=("operator",1,("operator",0,("number",(1,)),("number",(0,))),("number",(2,)))
        g,l,a,r=batch_targets([prefix(t)])
        n=GoalTree(10,"previous",16)
        p2=GoalTree(10,"parent",16)
        p2.load_state_dict(n.state_dict())
        pred=n.supervised(x,p,m,g,a,r)
        alt=p2.supervised(x,p,m,g,a,r)
        self.assertTrue(torch.equal(pred[0][:,0],alt[0][:,0]))
        self.assertFalse(torch.equal(pred[0][:,3],alt[0][:,3]))
        l2=loss(*alt,g,l)
        l2.backward()
        self.assertTrue(torch.isfinite(l2))
        self.assertGreater(float(p2.encoder.weight_hh_l0.grad.abs().sum()),0.)
        candidate=[(1,None),(0,None),(4,0),(4,1),(4,2)]
        self.assertTrue(tree_match(unroll(candidate)[1],t))
        self.assertFalse(tree_match(("operator",1,t[3],t[2]),t))
