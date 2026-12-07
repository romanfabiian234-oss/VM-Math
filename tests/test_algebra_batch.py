import unittest
from fractions import Fraction as Q
from algebra_adjoint import prepare_adjoint,adjoint


class AdjointBatch(unittest.TestCase):
    def test_reuse_different_queries_and_repeat(self):
        r=[({0:1,1:2},7),({2:3},9)]
        qs=({0:1},{0:1,1:2},{2:1},{2:1})
        p=prepare_adjoint(3,r)
        values=p.many(qs)
        self.assertEqual([k.answer for k in values],[None,Q(7),Q(3),Q(3)])
        self.assertEqual([k.status for k in values],
                         [adjoint(3,r,q).claim.status for q in qs])

    def test_global_contradiction_is_shared(self):
        p=prepare_adjoint(3,[({1:1},Q(2)),({1:1},Q(7))])
        self.assertEqual([x.status for x in p.many(({}, {0:1}))],["inconsistent"]*2)
