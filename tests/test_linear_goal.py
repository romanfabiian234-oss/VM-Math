import unittest
from fractions import Fraction as Q
from linear_goal import Claim, solve, verify


class GoalLinear(unittest.TestCase):
    def test_sum_is_known_when_neither_part_is_known(self):
        rows=[({0:1,1:1},Q(7,3)),({2:3},Q(9,4))]
        result=solve(3,rows,{0:1,1:1,2:2})
        self.assertEqual(result.answer,Q(23,6))
        self.assertTrue(verify(3,rows,{0:1,1:1,2:2},result))
        self.assertFalse(verify(3,rows,{0:1},result))
        under=solve(3,rows,{1:1})
        self.assertEqual(under.status,"underdetermined")
        self.assertTrue(verify(3,rows,{1:1},under))

    def test_disconnected_inconsistency_not_ignored(self):
        rows=[({0:1},7),({1:1},1),({1:2},3)]
        for split in (False,True):
            result=solve(2,rows,{0:1},split=split)
            self.assertEqual(result.status,"inconsistent")
            self.assertTrue(verify(2,rows,{0:1},result))
        result=solve(1,[({},1)],{})
        self.assertTrue(verify(1,[({},1)],{},result))

    def test_permuted_pivots_and_zero_query(self):
        rows=[({3:1},3),({1:1,2:3},4),({0:1,1:1},7),({2:2,3:1},9)]
        result=solve(4,rows,{0:1})
        self.assertEqual(result.answer,Q(12))
        self.assertTrue(verify(4,rows,{0:1},result))
        self.assertEqual(solve(4,rows,{}).answer,Q(0))

    def test_fraction_validation_and_forged_evidence(self):
        with self.assertRaises(ValueError):
            solve(2,[({0:.3},.7)],{0:1})
        self.assertFalse(verify(2,[({0:1},1)],{0:1},Claim("proved",Q(1),((1,Q(1)),))))

    def test_conditional_implication_without_witness_fails(self):
        rows=[({0:1},7),({1:1},1),({1:2},3)]
        forged=Claim("proved",Q(7),((0,Q(1)),),((Q(7),Q(1)),))
        self.assertFalse(verify(2,rows,{0:1},forged))

    def test_prepared_query_repeat_matches_fresh(self):
        from linear_goal import Prepared
        rows=[({0:1,1:2},5),({2:1},9)]
        p=Prepared(3,rows)
        for q in ({0:1},{2:2},{0:1,1:2},{0:1}):
            self.assertEqual(p.answer(q),solve(3,rows,q))

    def test_batch_rejects_forged_values_after_caching(self):
        from dataclasses import replace
        from linear_goal import Prepared, verify_batch
        rows=[({0:1},4)]
        q={0:1}
        good=Prepared(1,rows).answer(q)
        bad=replace(good,answer=Q(5))
        self.assertEqual(verify_batch(1,rows,[(q,good),(q,bad)]),(True,False))
        self.assertEqual(verify_batch(1,rows,[(q,replace(good,samples=((4,),)))]),(False,))
