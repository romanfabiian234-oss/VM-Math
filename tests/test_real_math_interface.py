import json
import unittest
from vm_math_exact import solve


class RealInterface(unittest.TestCase):
    def cmd(self,domain,p):
        return solve(domain,json.dumps(p))

    def test_open_boundary_does_not_get_included(self):
        a=self.cmd("poly-region",{"constraints":[{"numerator":[-1,1],"denominator":[1],"op":">="}],
                                 "domain":{"lo":1,"hi":2,"right_closed":True}})
        self.assertTrue(a["verified"])
        self.assertEqual([s["included"] for s in a["boundaries"]],[False,True])

    def test_missing_argument_is_not_attained(self):
        r=self.cmd("poly-extrema",{"numerator":[0,0,0,1],"denominator":[0,1],
                                   "lo":-2,"hi":2,"candidate":0,"which":"min"})
        self.assertEqual((r["status"],r["attainment"]),("optimal","unattained"))

    def test_infinite_ends_cannot_be_closed(self):
        a=self.cmd("poly-region",{"constraints":[{"numerator":[-1,1],"denominator":[1],"op":">="}],
                                  "domain":{"lo":None,"right_closed":True}})
        self.assertEqual(a["status"],"unsupported")
