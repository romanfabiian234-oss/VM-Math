import unittest
from fractions import Fraction as Q
from measured_range import Observation,lin_bounds,verify_sides


class MeasuredRange(unittest.TestCase):
    def test_split_witnesses_for_each_side(self):
        data=(Observation({0:1},3,2),Observation({0:1},5,1),
              Observation({0:1,1:1},7,0))
        b=lin_bounds(2,(),{0:1},data)
        self.assertEqual(b.low,Q(4))
        self.assertEqual(b.high,Q(5))
        self.assertNotEqual(b.lower_weights,b.upper_weights)
        self.assertTrue(verify_sides(2,(),{0:1},data,b))

    def test_unbounded_not_unknown_from_budget(self):
        self.assertEqual(lin_bounds(2,(),{1:1},[Observation({0:1},0,1)]).status,
                         "unbounded_goal")
        self.assertEqual(lin_bounds(1,(),{0:1},[Observation({0:1},0,1)],
                                    max_visits=1).status,"budget_outer")

    def test_known_rhs_and_bias(self):
        data=[Observation({0:1,1:1},5,Q(1,10))]
        b=lin_bounds(2,[({1:1},2)],{0:1},data)
        self.assertEqual((b.low,b.high),(Q(29,10),Q(31,10)))
        self.assertTrue(verify_sides(2,[({1:1},2)],{0:1},data,b))

    def test_calibration_breaks_shared_offset_only_when_declared(self):
        from measured_range import Sensor,tolerance_plan
        a=[Sensor({0:1,1:1},Q(1,4),1),Sensor({1:1},Q(1,4),2),
           Sensor({0:1},Q(1,10),8)]
        self.assertEqual(tolerance_plan(2,(),{0:1},a,Q(1,2))[:4],
                         ("planned",3,(0,1),Q(1,2)))
        self.assertEqual(tolerance_plan(2,(),{0:1},a,Q(1,4))[:4],
                         ("planned",8,(2,),Q(1,10)))

    def test_parallel_sensor_not_dominated_when_more_precise(self):
        from measured_range import Sensor,sparse_tolerance_plan
        a=[Sensor({0:5},2,1),Sensor({0:-2},Q(1,5),2),Sensor({0:1},Q(1,10),5)]
        self.assertEqual(sparse_tolerance_plan(1,(),{0:1},a,Q(1,5))[:4],
                         ("planned",2,(1,),Q(1,10)))
