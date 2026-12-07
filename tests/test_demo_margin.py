import unittest

from demo_margin import evaluate


class DemoMarginTest(unittest.TestCase):
    def test_known_dependency_changes_which_hypothesis_survives(self):
        rows=[('a',2,3,5),('b',2,3,5)]+[(str(i),2,3,6) for i in range(4)]
        wrong=evaluate(rows,(4,6))
        fixed=evaluate(rows,(4,6),dependence={str(i):'same-orig' for i in range(4)})
        self.assertEqual((wrong.result,wrong.best_required_faults),(24,2))
        self.assertEqual((fixed.result,fixed.best_required_faults,fixed.first_challenging_faults),(10,1,2))

    def test_conflicting_minimal_hypotheses_are_not_query_proofs(self):
        out=evaluate([('a',2,3,5),('b',2,3,6)],(4,6))
        self.assertEqual((out.status,out.result),('ambiguous',None))
