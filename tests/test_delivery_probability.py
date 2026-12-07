import unittest
from delivery_probability import HEADER,solve
from fractions import Fraction as Q


class DeliveryProbabilityTest(unittest.TestCase):
    def case(self,count):
        return '\n'.join((HEADER,'Group G1 arrives with probability 1/2.',
                          'Parcel P1 belongs to group G1 and is worth $5.00.',
                          'Parcel P2 belongs to group G1 and is worth $7.00.',
                          f'Record: exactly {count} parcels arrived.',
                          'What is the chance the arrived parcels are worth at least $9.00?'))

    def test_observations_can_be_impossible_for_a_shared_group(self):
        self.assertEqual(solve(self.case(1)).status,'impossible')
        exact=solve(self.case(2))
        self.assertEqual((exact.evidence,exact.tail),(Q(1,2),Q(1)))

    def test_assumption_is_explicit(self):
        self.assertEqual(solve(self.case(1).replace(HEADER,'Groups might be linked.')).status,'unsupported')
