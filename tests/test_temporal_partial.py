import unittest
from temporal_partial import compact,oracle

class PartialTemporalTest(unittest.TestCase):
    def test_unknown_cannot_restore_impossible(self):
        a=[(0,0),(0,1),(1,None)]
        self.assertEqual(compact(3,a)[0],{-1})
        self.assertEqual(compact(3,a)[0],oracle(3,a)[0])

    def test_choose_only_invariant_result(self):
        self.assertEqual(compact(2,[(0,1),(1,None)])[0],{1,2})
        with self.assertRaises(ValueError):compact(2,[(2,None)])
        with self.assertRaises(ValueError):compact(2,[(1,3)])
