import unittest
import torch

from learned_trace_planner import MENTIONS,batch
from neural_contrast_corpus import pairs,reorder,unseen_group
from train_factor_planner import Factor,Packed,measure_pairs


class NeuralContrast(unittest.TestCase):
    def setUp(self):
        self.v=[""]*6+["mike","jake","sarah","maria","john","anna",
                      "emma","paul","james","lisa","jenny","jack","tickets","take"]

    def test_no_training_structure_leakage(self):
        data,audit=pairs(self.v,36,True,4017)
        self.assertEqual(len(data),36)
        for first,last in data:
            self.assertFalse(unseen_group(first[2]))
            self.assertFalse(unseen_group(last[2]))
            self.assertFalse(unseen_group(reorder(last[2])))
            self.assertEqual(first[1],last[1])
        self.assertGreater(audit["distractor"],0)

    def test_reference_reordering_maps_the_two_slots(self):
        t=[(0,(0,),(2,)),(1,(1,),(3,)),(1,(MENTIONS,),(MENTIONS+1,))]
        r=reorder(t)
        self.assertEqual(r,[t[1],t[0],(1,(MENTIONS+1,),(MENTIONS,))])
        self.assertEqual(reorder(r),t)

    def test_encoder_no_other_row_padding_dependency(self):
        data,_=pairs(self.v,20,False,605733)
        rows=[case for pair in data for case in pair]
        idx=max(range(len(rows)),key=lambda j:len(rows[j][0]))
        short=min(range(len(rows)),key=lambda j:len(rows[j][0]))
        mixed=batch(rows,[short,idx])
        solo=batch(rows,[short])
        for cls in (Packed,Factor):
            t=cls(len(self.v),d=24)
            t.eval()
            with torch.no_grad():
                a=t(*mixed[:3],4)
                b=t(*solo[:3],4)
            for x,y in zip(a,b):
                self.assertTrue(torch.allclose(x[0],y[0],atol=5e-6,rtol=5e-5))
        m=measure_pairs(t,data)
        self.assertEqual((m["pairs"],m["rows"]),(20,40))

    def test_planner_digit_operator_mapping(self):
        from fractions import Fraction as Q
        from pathlib import Path
        from audit_neural_plan_execution import arithmetic,calc
        net=arithmetic(Path("checkpoints/neural-digit37-pairs.npz"))
        self.assertEqual(calc(net,0,Q(9),Q(4)),13)
        self.assertEqual(calc(net,1,Q(9),Q(4)),5)
        self.assertEqual(calc(net,2,Q(9),Q(4)),36)
        self.assertIsNone(calc(net,3,Q(9),Q(4)))
        self.assertIsNone(calc(net,2,Q(90),Q(40)))
