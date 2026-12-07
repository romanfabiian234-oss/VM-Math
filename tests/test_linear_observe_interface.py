import unittest
import json
from vm_math_exact import solve


class LinearObservationCLI(unittest.TestCase):
    def spec(self, obs,goal=None):
        return dict(variables=["x","bias","z"],unit="g",observations=obs,
                    target=goal or {"x":1})

    def get(self,x):
        return solve("linear-observe",json.dumps(x))

    def test_calibrated_range_and_exact(self):
        m=[dict(terms={"x":1,"bias":1},reading=10,radius="1/4"),
           dict(terms={"bias":1},reading=3,radius="1/4")]
        r=self.get(self.spec(m))
        self.assertEqual((r["status"],r["minimum"],r["maximum"]),
                         ("range","13/2","15/2"))
        self.assertTrue(r["verified"])
        for a in m:
            a["radius"]=0
        r=self.get(self.spec(m))
        self.assertEqual((r["status"],r["value"]),("exact","7"))

    def test_unbounded_and_orthogonal_contradiction(self):
        m=[dict(terms={"x":1,"bias":1},reading=10,radius=0)]
        self.assertEqual(self.get(self.spec(m))["status"],"unbounded")
        m += [dict(terms={"z":1},reading=3,radius=1),
              dict(terms={"z":1},reading=9,radius=1)]
        self.assertEqual(self.get(self.spec(m))["status"],"inconsistent")

    def test_input_does_not_invent_unit(self):
        spec=self.spec([])
        spec["unit"]="guess my units"
        self.assertEqual(self.get(spec)["status"],"unsupported")

    def test_undeclared_field_or_name_refuses(self):
        q=self.spec([dict(terms={"other":1},reading=0,radius=1)])
        self.assertEqual(self.get(q)["status"],"unsupported")
        q=self.spec([dict(terms={"x":1},reading=0,radius=-1)])
        self.assertEqual(self.get(q)["status"],"unsupported")
