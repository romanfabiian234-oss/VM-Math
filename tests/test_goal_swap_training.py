import unittest

import numpy as np
import torch

from fractions import Fraction
from learned_trace_planner import MENTIONS
from neural_contrast_corpus import pairs
from neural_trace_corpus import mentions
from train_constant_planner import CORE, batch
from train_goal_swap import contrast, lift, swapped_scores


class GoalSwapTraining(unittest.TestCase):
    def test_records_match_verified_math_and_change_target(self):
        v=[""]*6+["mike","jake","sarah","maria","john","anna",
                  "emma","paul","james","lisa","jenny","jack"]
        for training,varied in ((False,False),(True,True)):
            records=[]
            panel,_=pairs(v,80,training,605733,records=records,varied=varied)
            self.assertEqual(len(records),160)
            self.check_panel(panel,records)

    def check_panel(self,panel,records):
        for (a,b),x,y in zip(panel,records[::2],records[1::2],strict=True):
            self.assertNotEqual(x["answer"],y["answer"])
            self.assertEqual(a[1],b[1])
            for row,r in zip((a,b),(x,y),strict=True):
                values=[n for _,n in mentions(r["question"],words=False)]
                results=[]
                def operand(sel):
                    self.assertEqual(len(sel),1)
                    i=sel[0]
                    return values[i] if i<MENTIONS else results[i-MENTIONS]
                for op,l,r0 in row[2]:
                    x0,y0=operand(l),operand(r0)
                    results.append((x0+y0,x0-y0,x0*y0)[op])
                self.assertEqual(results[-1],Fraction(r["answer"][5:]))
    def test_link_starts_as_exact_baseline_and_masks_decimal(self):
        from learned_goal_link import GoalLink
        from train_constant_planner import ConstantFactor
        vocab=["<pad>","<unk>","<question>",".","?","a","2","3","said"]
        net=GoalLink(vocab)
        base=ConstantFactor(len(vocab),True)
        net.load_state_dict(base.state_dict(),strict=False)
        tok=torch.tensor([[2,8,3,6,3,7,5,4,0]])
        self.assertEqual(net.question(tok).tolist(),[[False,False,False,True,True,True,True,True,False]])
        pos=torch.zeros((1,MENTIONS),dtype=torch.long)
        pos[:,0]=3
        valid=pos>0
        for x,y in zip(base(tok,pos,valid,2),net(tok,pos,valid,2),strict=True):
            self.assertTrue(torch.equal(x,y))

    def test_common_targets_are_not_negative_and_stop_is_masked(self):
        shared=(0,(0,),(1,))
        a=([2,6,7,8,9],[1,2,3,4],[shared,(1,(MENTIONS,),(2,))])
        b=([2,6,7,8,9],[1,2,3,4],[shared,(1,(2,),(MENTIONS,))])
        pos=lift(a)[2][1]
        self.assertEqual(pos[1],(CORE,))
        _,_,_,o,l,r=batch([lift(a),lift(b)],np.arange(2))
        z,p,q=(torch.zeros(s,requires_grad=True) for s in ((2,3,5),l.shape,r.shape))
        _,_,count=swapped_scores((z,p,q),o,l,r)
        self.assertEqual(count.tolist(),[2,2])
        baseline=contrast((z,p,q),o,l,r)
        baseline.backward()
        self.assertEqual(float(p.grad[:,0].abs().sum()),0)
        self.assertEqual(float(z.grad.abs().sum()),0)
        with torch.no_grad():
            p[l]=1
            q[r]=1
        self.assertLess(float(contrast((z,p,q),o,l,r)),float(baseline))
        with self.assertRaises(ValueError):
            swapped_scores((z[:1],p[:1],q[:1]),o[:1],l[:1],r[:1])


if __name__=="__main__":
    unittest.main()
