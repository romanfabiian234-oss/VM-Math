import unittest
from polynomial_boundary import audit,cases

class BoundaryPanelTest(unittest.TestCase):
    def test_positive_and_negative_panel(self):
        groups=audit(392,2)["groups"]
        for label in ("alpha_and_order","signed_and_repeated","certified_large_fallback","derivative"):
            self.assertEqual(groups[label]["correct"],groups[label]["n"])
        for label in ("removable_hole","irrational_incomplete","singular_system","target_bound"):
            self.assertEqual(groups[label]["correct_refusal"],groups[label]["n"])
