import unittest
import json
from vm_math_exact import solve


class BoxInterface(unittest.TestCase):
    def cmd(self,p):
        return solve("box-min",json.dumps(p))

    def test_quadratic_closed_goal(self):
        z=self.cmd({"terms":[[2,0,1],[0,2,1],[1,0,-1]],"box":[[0,1],[-1,1]]})
        self.assertEqual((z["status"],z["minimum_lower"],z["feasible_point"]),
                         ("exact","-1/4",["1/2","0"]))

    def test_no_number_without_feasibility_witness(self):
        z=self.cmd({"terms":[[1,0,1]],"box":[[-1,1],[-1,1]],"budget":1,
                    "constraints":[[[1,0,1],[0,0,"-1/13"]],
                                   [[1,0,-1],[0,0,"1/13"]]]})
        self.assertEqual(z["status"],"feasibility_unknown")
        self.assertIsNone(z["feasible_upper"])

    def test_negative_constraint_and_invalid_duplicate_terms(self):
        a=self.cmd({"terms":[[0,0,1]],"box":[[0,1],[0,1]],"constraints":[[[0,0,-1]]]})
        self.assertEqual(a["status"],"infeasible")
        self.assertEqual(self.cmd({"terms":[[0,0,1],[0,0,2]],"box":[[0,1],[0,1]]})["status"],
                         "unsupported")
