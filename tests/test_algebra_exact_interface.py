import json
import unittest
from vm_math_exact import solve


class LinearBatchInterface(unittest.TestCase):
    def run_system(self,p):
        return solve("linear-exact",json.dumps(p))

    def test_two_explicit_queries_kept_separate(self):
        p={"variables":["a","b"],"equations":[{"terms":{"a":1,"b":1},"equals":"7/2"}],
           "goals":[{"a":1},{"a":1,"b":1}]}
        z=self.run_system(p)
        self.assertEqual(z["answers"],[{"status":"underdetermined"},{"status":"exact","value":"7/2"}])

    def test_global_contradiction_not_masked_by_known_answer(self):
        p={"variables":["a","b"],"equations":[{"terms":{"a":1},"equals":2},
                       {"terms":{"b":1},"equals":3},{"terms":{"b":1},"equals":4}],
           "goals":[{"a":1}]}
        self.assertEqual(self.run_system(p)["status"],"inconsistent")

    def test_no_guess_if_field_unrecognized(self):
        p={"variables":["a"],"equations":[],"goals":[{"missing":1}]}
        self.assertEqual(self.run_system(p)["status"],"unsupported")
