from fractions import Fraction as Q
import unittest
from polynomial_region import Rule,Window,region,check


class Region(unittest.TestCase):
    def test_open_domain_cut_is_excluded_even_if_formula_has_zero(self):
        p=(Rule((-1,1),(1,),">="),)
        w=Window(Q(1),Q(2),False,True)
        got=region(p,w)
        self.assertEqual(got.intervals,(False,True,False))
        self.assertEqual(got.selected_roots,(False,True))
        self.assertTrue(check(p,w,got))

    def test_singleton_keeps_only_when_endpoint_valid_for_every_rule(self):
        r=(Rule((-1,1),(1,),">="),Rule((1,),(1,),"!="))
        self.assertEqual(region(r,Window(Q(1),Q(1),True,True)).selected_roots,(True,))
        self.assertEqual(region(r,Window(Q(1),Q(1),True,False)).status,"empty_domain")
