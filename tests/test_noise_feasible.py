import unittest
from fractions import Fraction as Q
from measured_range import Observation
from noise_feasible import fme,verify_feasible


class NoiseFeasible(unittest.TestCase):
    def test_certificate_includes_auxiliary_conflict(self):
        obs=[Observation({0:1},0,1),Observation({1:1},0,1),Observation({1:1},3,1)]
        b=fme(2,(),obs)
        self.assertEqual(b.status,"infeasible")
        self.assertTrue(verify_feasible(2,(),obs,b))

    def test_unbounded_system_can_be_feasible(self):
        g=fme(2,[({1:1},2)],[])
        self.assertEqual(g.witness,(Q(0),Q(2)))
        self.assertTrue(verify_feasible(2,[({1:1},2)],[],g))

    def test_small_work_limit_is_not_infeasibility(self):
        obs=[Observation({0:1,1:i},0,1) for i in (1,2,3)]
        self.assertEqual(fme(2,(),obs,cap=1).status,"resource_bound")

    def test_projected_endpoints_prove_tightness(self):
        from noise_feasible import project_goal,check_projected
        obs=[Observation({0:1},3,2),Observation({1:1},7,4),
             Observation({0:1,1:1},9,1)]
        got=project_goal(2,(),obs,{0:1})
        self.assertEqual((got.lower,got.upper),(Q(1),Q(5)))
        self.assertTrue(check_projected(2,(),obs,{0:1},got))
        from dataclasses import replace
        self.assertFalse(check_projected(2,(),obs,{0:1},replace(got,upper=Q(6))))
