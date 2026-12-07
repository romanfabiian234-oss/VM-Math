import unittest
from fractions import Fraction as Q

from probability_scope_guard import resolve


class ProbabilityScopeGuardTest(unittest.TestCase):
    def test_same_nontrivial_probability_despite_ambiguous_count(self):
        e=((1,0,Q(1,2)),(0,7,Q(2,3)))
        x=resolve(e,1,5,mode='both-readings')
        self.assertEqual((x.status,x.probability),('proved',Q(2,3)))

    def test_impossible_reading_cannot_be_removed_without_contract(self):
        e=((1,7,Q(1,2)),)
        self.assertEqual(resolve(e,2,5,mode='both-readings').status,'ambiguous')
        self.assertEqual(resolve(e,2,5,mode='given-count').status,'impossible')

    def test_any_other_unknown_is_not_count_ambiguity(self):
        self.assertEqual(resolve((),0,0,mode='unparsed').status,'unsupported')
