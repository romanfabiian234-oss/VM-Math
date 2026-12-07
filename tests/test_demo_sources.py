import unittest
from fractions import Fraction as Q
from demo_sources import infer_sources


class DemoSourcesTest(unittest.TestCase):
    def test_replicated_wrong_rows_not_multiple_sources(self):
        rows=[('a',2,3,5),('b',2,3,5),('c',2,3,5)]+[('bad',2,3,6)]*200
        a=infer_sources(rows,(4,7),faults=1)
        self.assertEqual((a.status,a.results),('proved',{Q(11)}))
        self.assertEqual(infer_sources(rows,(4,7),faults=0).status,'contradictory')

    def test_violation_of_assumed_fault_cap_can_mislead(self):
        rows=[('a',2,3,5),('b',2,3,6),('c',2,3,6)]
        a=infer_sources(rows,(4,7),faults=1)
        self.assertEqual((a.status,a.results),('proved',{Q(28)}))
        b=infer_sources(rows,(4,7),faults=2)
        self.assertEqual(b.status,'ambiguous')
