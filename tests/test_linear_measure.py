import unittest
from linear_measure import Measurement,certify_value,choose


class LinearMeasure(unittest.TestCase):
    def test_two_cheap_observations_beat_expensive_direct(self):
        a=(Measurement({0:1,1:1},2),Measurement({1:1},2),Measurement({0:1},9))
        g=choose(2,(),{0:1},a)
        self.assertEqual(g.cost,4)
        self.assertEqual(g.indices,(0,1))
        self.assertEqual(certify_value(2,(),{0:1},a,g.indices,[8,3]).answer,5)

    def test_unidentifiable_vs_bound(self):
        a=(Measurement({0:1},2),Measurement({1:1},2))
        self.assertEqual(choose(3,(),{2:1},a).status,"unidentifiable")
        self.assertEqual(choose(3,(),{0:1,1:1},a,max_visits=1).status,"resource_bound")

    def test_quotient_and_already_identified(self):
        a=(Measurement({0:1,1:1},7),)
        self.assertEqual(choose(2,({0:1},),{0:1},a).cost,0)
        self.assertEqual(choose(2,({0:1},),{1:1},a).cost,7)

    def test_pruning_only_loses_unneeded_noiseless_parallel_rows(self):
        from linear_measure import choose_pruned
        rows=(Measurement({0:1,1:1},5),Measurement({0:-2,1:-2,2:3},2),
              Measurement({1:1},2),Measurement({0:1},7))
        p=choose_pruned(3,({2:1},),{0:1},rows)
        self.assertEqual(p.indices,(1,2))
        self.assertEqual(p.cost,4)
