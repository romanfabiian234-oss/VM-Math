import unittest
from algebra_support import build,features,local_proof,Case


class Support(unittest.TestCase):
    def test_evidence_from_planted_consistent_base(self):
        c=build(8361,"affine",3,9)
        self.assertEqual(local_proof(c,c.planted)[0],"proved")
        self.assertEqual(features(c,3).shape[1],12)

    def test_false_local_answer_rejected_by_global_check(self):
        p=Case(2,(({0:1},7),({1:1},3),({1:1},9)),{0:1},(0,))
        self.assertEqual(local_proof(p,(0,),check_global=False),("proved",7))
        self.assertEqual(local_proof(p,(0,))[0],"global_conflict")

    def test_features_do_not_change_under_equivalent_scaling(self):
        import numpy as np
        from algebra_invariance_probe import transform
        c=build(8361,"window",3,9)
        d,back=transform(c,2502)
        self.assertTrue(np.allclose(features(c,3,True)[back],features(d,3,True)))
