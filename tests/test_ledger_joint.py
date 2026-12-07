import unittest

from ledger_joint import joint,marginals
from ledger_joint_probe import forward,panel


class LedgerJointTest(unittest.TestCase):
    def test_full_worlds_signed_and_conflicting(self):
        for kind in ('conflict','joint_affine','mixed'):
            for w,q,b in panel(646882,kind,72):
                self.assertEqual(joint(w,q,base=b).values,forward(w,q,b))

    def test_conflict_witness_must_be_the_same_world(self):
        w=((1,0,10),(0,1,10),(1,1,10))
        self.assertEqual(joint(w,(1,1)).values,(10,20))
        w=((1,1,0),)
        self.assertEqual(marginals(w,(0,1)),(0,0))
        self.assertEqual(joint(w,(0,1)).status,'inconsistent')

    def test_no_observation_effect_still_affects_answer(self):
        self.assertEqual(joint(((0,0,-5),(0,0,8)),(0,0),base=10).values,(5,18))
        self.assertEqual(joint((),(0,0),base=10).values,(10,10))
