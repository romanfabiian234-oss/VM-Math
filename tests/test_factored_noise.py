import unittest
from fractions import Fraction as Q
from factored_noise import factored
from measured_range import Observation


class FactoredNoise(unittest.TestCase):
    def test_add_distinct_component_extrema(self):
        p=factored(2,(),[Observation({0:1},2,1),Observation({1:1},5,2)],{0:1,1:-1})
        self.assertEqual((p.low,p.high),(Q(-6),Q(0)))
        self.assertEqual(p.checked_components,2)

    def test_even_unbounded_goal_does_not_hide_remote_conflict(self):
        p=factored(2,(),[Observation({1:1},3,1),Observation({1:1},9,1)],{0:1})
        self.assertEqual(p.status,"inconsistent")
        self.assertEqual(factored(2,(),[Observation({},3,1)],{0:1}).status,"inconsistent")
