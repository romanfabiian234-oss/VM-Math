import unittest

from ledger_superincreasing import greedy_certificate


class GreedyCertificateTest(unittest.TestCase):
    def test_signed_and_axis_swap(self):
        a=greedy_certificate(((6,-2,4),(7,4,8),(8,10,9)),(13,2))
        self.assertEqual((a.path,a.result.values),('axis-1',(12,12)))

    def test_other_observation_not_ignored(self):
        a=greedy_certificate(((2,4,9),(5,4,12)),(5,8))
        self.assertEqual(a.result.status,'inconsistent')

    def test_sparse_but_nonidentified(self):
        a=greedy_certificate(((3,5,9),(5,8,20),(7,11,10)),(8,13))
        self.assertIsNone(a.result)
