import unittest

from neural_paired_metrics import paired_changes


class PairedMetrics(unittest.TestCase):
    def test_counts_and_exact_probability(self):
        x=paired_changes([1,2,3],[1,4,5,6,7])
        self.assertEqual((x["both"],x["gained"],x["lost"],x["delta"]),(1,4,2,2))
        self.assertAlmostEqual(x["p_exploratory"],.6875)
        self.assertEqual(paired_changes([],[])["p_exploratory"],1)
        self.assertEqual(paired_changes([],range(6))["p_exploratory"],.03125)


if __name__=="__main__":
    unittest.main()
