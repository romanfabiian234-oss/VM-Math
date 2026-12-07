import unittest
from fractions import Fraction as Q
from measured_range import Observation
from robust_observations import robust


class RobustObservations(unittest.TestCase):
    def test_two_explanations_are_not_one_range(self):
        data=[Observation({0:1},2,1),Observation({0:1},8,1)]
        p=robust(1,(),data,{0:1},1)
        self.assertEqual(p.ranges,((Q(1),Q(3)),(Q(7),Q(9))))
        self.assertEqual(p.minimum_ignored,1)

    def test_silent_repair_does_not_detect_limits(self):
        data=[Observation({0:1},0,0),Observation({0:1},8,0),Observation({0:1},9,0)]
        self.assertEqual(robust(1,(),data,{0:1},1).status,"inconsistent")
        v=robust(1,(),data,{0:1},2,max_scenarios=1)
        self.assertEqual((v.status,v.ranges),("resource_bound",()))

    def test_consistent_input_can_still_have_declared_outliers(self):
        data=[Observation({0:1},0,1),Observation({0:1},1,1)]
        a=robust(1,(),data,{0:1},1)
        self.assertEqual(a.ranges,((Q(-1),Q(2)),))
        self.assertEqual(a.minimum_ignored,0)

    def test_proportional_strip_with_negative_scaling(self):
        from robust_observations import parallel_conflicts
        bank=[Observation({0:1},5,1),Observation({0:-2},-12,1),
              Observation({0:-1},-8,1)]
        self.assertIn((0,2),parallel_conflicts(1,(),bank))
        self.assertNotIn((0,1),parallel_conflicts(1,(),bank))
        self.assertEqual(robust(1,(),bank,{0:1},1,pairs_first=True).ranges,
                         robust(1,(),bank,{0:1},1).ranges)
