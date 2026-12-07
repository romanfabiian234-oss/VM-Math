import unittest
from fractions import Fraction as Q
from scanner_stories import QUERY,HEADER,solve


class ScannerStoryTest(unittest.TestCase):
    def form(self,middle):
        return '\n'.join((HEADER,'Shipment D1 brings 1 parcels worth 8 credits if it arrives; probability 1/2.',
                         'Shared error 0 has probability 1.','Scanner S0 reported 1 parcels.',
                         'Scanner S0 has private error 0 with probability 1.',*middle,QUERY))

    def test_simple_exact(self):
        self.assertEqual(solve(self.form(())).mean,Q(8))

    def test_no_private_model_assumption(self):
        text=self.form(('Scanner S1 reported 1 parcels.',))
        self.assertEqual(solve(text).status,'unsupported')
