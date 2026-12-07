import unittest
from fractions import Fraction as Q
from measured_range import Observation
from reduce_noise import via_equalities


class ReduceNoise(unittest.TestCase):
    def test_affine_offset_subtracted_and_added_once(self):
        v=via_equalities(2,[({0:1,1:-2},3)],[Observation({0:1},12,1)],{1:1})
        self.assertEqual((v.low,v.high),(Q(4),Q(5)))
        self.assertEqual(v.endpoints,((Q(11),Q(4)),(Q(13),Q(5))))

    def test_exact_coordinates_and_conflict_in_reading(self):
        eq=[({0:1},2)]
        self.assertEqual(via_equalities(1,eq,[Observation({0:1},13,1)],{0:1}).status,
                         "infeasible")
        p=via_equalities(1,eq,[Observation({0:1},2,1)],{0:1})
        self.assertEqual((p.low,p.high),(Q(2),Q(2)))
