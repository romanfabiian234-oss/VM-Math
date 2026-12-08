import unittest

from audit_goal_tree_routes import measure,separated


def qty(*indices):
    return "number",indices


class TreeRouteAttributionTest(unittest.TestCase):
    def test_repeated_pointer_and_offline_child_alignment(self):
        r=("operator",0,qty(0,3),qty(1))
        self.assertTrue(separated(r))
        self.assertFalse(separated(("operator",0,qty(0,3),qty(3))))
        reversed_tree=("operator",0,qty(1),qty(3))
        self.assertEqual(measure(reversed_tree,r)["both_children_at_correct_root"],1)
        n=measure(("operator",0,qty(1),qty(1)),r)
        self.assertEqual(n["one_child_at_correct_root"],1)
        self.assertEqual(n["predict_repeated_in_distinct_rows"],1)
