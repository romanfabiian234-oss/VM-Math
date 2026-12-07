import unittest

from ledger_joint_probe import forward,panel
from ledger_split import split_exact


class LedgerSplitTest(unittest.TestCase):
    def test_matches_exhaustive_with_collisions(self):
        for mode in ('conflict','joint_affine','mixed'):
            for w,q,b in panel(731913,mode,75):
                self.assertEqual(split_exact(w,q,base=b).values,forward(w,q,b))

    def test_resource_limits_do_not_claim_an_answer(self):
        for opts in ({'world_limit':2},{'item_limit':1},{'state_limit':1}):
            got=split_exact(((1,1,6),(1,1,9)),(1,1),**opts)
            self.assertEqual((got.status,got.values),('unresolved',None))
