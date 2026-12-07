import unittest

from parcel_word import END,START,solve


class ParcelWordTest(unittest.TestCase):
    def story(self, clue):
        return '\n'.join((START,'Parcel A7 weighs 250 g and costs $3.65 to ship.',
                          'Shipping parcel B2 costs $7.31; it weighs 0.500 kg.',
                          'For parcel C8, the postage is $5.09 and the weight is 500 g.',
                          clue, END))

    def test_exact_range_with_mixed_units(self):
        a=solve(self.story('Exactly 2 parcels shipped, weighing 0.750 kg together.'))
        self.assertEqual((a.status,a.cents),('ambiguous',(874,1096)))

    def test_negative_or_inconsistent_not_answered(self):
        a=self.story('Exactly 2 parcels shipped, weighing 701 g together.')
        self.assertEqual(solve(a).status,'inconsistent')
        self.assertEqual(solve(a.replace('250 g','250.1 g')).status,'unsupported')
        self.assertEqual(solve(a.replace('C8','A7')).status,'unsupported')
