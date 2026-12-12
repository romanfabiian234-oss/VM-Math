"""Synthetic regression of unchanged typed-ratio stage composition."""
import unittest
from fractions import Fraction
from d12xsr_quantity_intent import Intent as I,ratio
class Stages(unittest.TestCase):
    def test_exact_half_precedes_whole_capacity(self):
        self.assertEqual(ratio(217,2,I.EXACT).status,'abstain')
        self.assertEqual(ratio(217,30,I.MAX_WHOLE).value,7)
        half=ratio(210,2,I.EXACT)
        self.assertEqual(half.value,105)
        self.assertEqual(ratio(half.value,15,I.MAX_WHOLE).value,7)
    def test_equal_whole_allocation_condition_is_not_canceled(self):
        self.assertEqual(ratio(401,4,I.EXACT).status,'abstain')
        self.assertEqual(401-4*60,161)
        allocation=ratio(400,4,I.EXACT)
        self.assertEqual(4*(allocation.value-60),160)
    def test_rounding_placement_is_a_semantic_condition(self):
        self.assertEqual(ratio(13*3,4,I.REQUIRED_WHOLE).value,10)
        self.assertEqual(3*ratio(13,4,I.REQUIRED_WHOLE).value,12)
    def test_continuous_intermediate_can_be_fractional(self):
        self.assertEqual(ratio(13,7,I.CONTINUOUS).value*7,13)
        self.assertEqual(ratio(13,7,I.EXACT).status,'abstain')
    def test_money_granularity_is_explicit(self):
        # Numerators below are in cents, not dollars. A constant daily
        # installment and permission to overpay are independent assumptions.
        self.assertEqual(ratio(105,2,I.CONTINUOUS).value,Fraction(105,2))
        self.assertEqual(ratio(105,2,I.REQUIRED_WHOLE).value,53)
    def test_unknown_stays_unknown_when_divisible(self):
        self.assertEqual(ratio(400,200,I.UNKNOWN).status,'abstain')
    def test_constructed_stage_grid(self):
        odd=valid=changed=0
        for a in range(1,51):
            for b in range(11):
                total=a*(b+1);half=ratio(total,2,I.EXACT)
                for per in range(1,16):
                    flat=ratio(total,2*per,I.MAX_WHOLE)
                    if total%2:self.assertEqual(half.status,'abstain');odd+=1
                    else:self.assertEqual(ratio(half.value,per,I.MAX_WHOLE).value,flat.value);valid+=1
        for n in range(1,21):
            for d in range(1,11):
                for k in range(1,8):
                    pooled=ratio(n*k,d,I.REQUIRED_WHOLE).value
                    separate=ratio(n,d,I.REQUIRED_WHOLE).value*k
                    self.assertLessEqual(pooled,separate);changed+=pooled!=separate
        self.assertEqual((odd,valid,changed),(2250,6000,728))
if __name__=='__main__':unittest.main()
