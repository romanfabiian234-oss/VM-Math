import unittest

import numpy as np
import torch

from audit_neural_residue_guard import check,benchmark,mutations
from fit_answer_selective_confidence import FEATURES,features,stats,top
from vm_math_affine_neural_demo import model_for


class SelectiveNumericStudyTests(unittest.TestCase):
    def test_rank_half_tiebreak_and_outcome_denominator(self):
        scores=np.array([.5,.4,.4,.1]);ids=[11,15,18,20];y=np.asarray([0,1,0,0],bool)
        a=top(scores,ids,2);b=top(scores,ids,2,True)
        self.assertEqual(stats(a,y,ids,9)["kept_correct"],1)
        self.assertEqual(stats(b,y,ids,9)["kept_correct"],0)
        self.assertEqual(stats(a,y,ids,9)["questions"],9)
        self.assertEqual(stats(a,y,ids,9)["finished"],4)

    def test_program_features_do_not_need_answer_fields(self):
        zz=torch.rand((1,3,5));q=torch.rand((1,3,7))
        t=features((zz,q,q),[[(0,0,1),(4,1,1),(1,0,1)]],torch.tensor([[2,7,8]]),torch.tensor([[True,True]]))
        self.assertEqual(t.shape,(1,len(FEATURES)))
        self.assertEqual(t[0,0],1.)

    def test_guard_preserves_unknown_and_modulo_limit(self):
        model,_=model_for(37)
        rows=[(0,10,11,21),(0,10,11,22),(0,10,11,52),(3,62,31,2),(0,10,11,None)]
        self.assertEqual(check(model,rows),["agree","disagree","agree","unknown","unknown"])
        a,b=mutations(benchmark())
        self.assertEqual(len(a),len(b))
        self.assertGreater(len(a),1100)
