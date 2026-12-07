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

    def test_outlier_budget_explicit_and_disjoint_ranges_kept(self):
        items=[dict(terms={"x":1},reading=2,radius=1),dict(terms={"x":1},reading=8,radius=1)]
        spec=self.spec(items)
        self.assertEqual(self.get(spec)["status"],"inconsistent")
        spec["bad_observations"]=1
        got=self.get(spec)
        self.assertEqual(got["ranges"],[["1","3"],["7","9"]])
        self.assertEqual(got["allowed_outliers"],1)
        self.assertTrue(got["verified"])

    def test_known_equations_never_discarded(self):
        spec=self.spec([dict(terms={"x":1},reading=5,radius=1)])
        spec.update(known=[dict(terms={"x":1},equals=1),dict(terms={"x":1},equals=2)],
                    bad_observations=1)
        self.assertEqual(self.get(spec)["status"],"inconsistent")

    def test_loss_of_only_measurement_leaves_all_values(self):
        spec=self.spec([dict(terms={"x":1},reading=5,radius=1)])
        spec["bad_observations"]=1
        self.assertEqual(self.get(spec)["ranges"],[[None,None]])
