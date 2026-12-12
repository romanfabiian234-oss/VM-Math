import unittest
from fractions import Fraction
from d12xsr_quantity_intent import Intent,ratio
from d12xsr_quantity_intent import Intent as I
from d12xsr_ratio_guard import guard

class Controls(unittest.TestCase):
 def test_capacity_and_coverage_are_different_contracts(self):
  self.assertEqual(ratio(400,201,I.MAX_WHOLE).value,1)
  self.assertEqual(ratio(400,201,I.REQUIRED_WHOLE).value,2)
  self.assertEqual(ratio(400,201,I.EXACT).status,'abstain')
 def test_divisibility_does_not_establish_semantics(self):
  self.assertEqual(ratio(400,200,I.UNKNOWN).status,'abstain')
  self.assertEqual(ratio(400,200,I.EXACT).value,2)
 def test_signed_math_not_signed_count_capacity(self):
  self.assertEqual(ratio(-6,3,I.EXACT).value,-2)
  self.assertEqual(ratio(-7,3,I.CONTINUOUS).value,Fraction(-7,3))
  self.assertEqual(ratio(-6,3,I.MAX_WHOLE).status,'invalid_domain')
  self.assertEqual(ratio(6,-3,I.REQUIRED_WHOLE).status,'invalid_domain')
 def test_zero_divisor_invalid_for_every_intent(self):
  for intent in I:self.assertEqual(ratio(0,0,intent).status,'invalid_domain')
 def test_strict_types(self):
  for n,d,intent in((True,2,I.EXACT),(1.,2,I.EXACT),(1,False,I.EXACT),(1,2,'exact_integer_ratio')):
   with self.assertRaises(ValueError):ratio(n,d,intent)
 def test_rational_not_silently_rounded(self):
  self.assertEqual(ratio(400,201,I.CONTINUOUS).value,Fraction(400,201))
 def test_nonnegative_count_boundary(self):
  self.assertEqual(ratio(0,7,I.MAX_WHOLE).value,0)
  self.assertEqual(ratio(0,7,I.REQUIRED_WHOLE).value,0)

class Cases(unittest.TestCase):
 def test_no_sum_fallback(self):
  for intent in Intent:self.assertNotEqual(guard(400,201,intent,801).status,'point_value_validated')
 def test_correct_type_specific_answers(self):
  for intent,value in((Intent.MAX_WHOLE,1),(Intent.REQUIRED_WHOLE,2),(Intent.CONTINUOUS,Fraction(400,201))):self.assertEqual(guard(400,201,intent,value).status,'point_value_validated')
  self.assertEqual(guard(400,201,Intent.EXACT,1).status,'abstain')
 def test_unknown_remains_unknown_even_numerical_consensus(self):
  self.assertEqual(guard(400,200,Intent.UNKNOWN,2).status,'abstain')
 def test_signed_exact_not_nonnegative_projection(self):
  self.assertEqual(guard(-6,3,Intent.EXACT,-2).status,'point_value_validated')
  self.assertEqual(guard(-6,3,Intent.MAX_WHOLE,-2).status,'invalid_domain')
 def test_types_no_false_numerical_proof(self):
  for candidate in(True,2.,float('nan'),float('inf'),'2'):
   self.assertEqual(guard(4,2,Intent.EXACT,candidate).status,'abstain')
  self.assertEqual(guard(4,2,Intent.EXACT,Fraction(2,1)).status,'point_value_validated')
 def test_missing_and_undefined_never_answers(self):
  self.assertEqual(guard(4,2,Intent.EXACT,None).status,'abstain')
  self.assertEqual(guard(4,0,Intent.EXACT,0).status,'invalid_domain')
 def test_point_validation_not_full_semantics(self):
  self.assertFalse(guard(4,2,Intent.EXACT,2).semantic_equivalence_proven)

class Grid(unittest.TestCase):
 def test_controlled_typed_grid(self):
  eligible=false_refusal=false_accept=unknown=outside=signed=0
  for n in range(201):
   for d in range(1,31):
    for intent in Intent:
     expected=ratio(n,d,intent)
     if expected.status=='answer':
      eligible+=1
      false_refusal+=guard(n,d,intent,expected.value).status!='point_value_validated'
      false_accept+=guard(n,d,intent,expected.value+1).status=='point_value_validated'
     elif intent is Intent.UNKNOWN:unknown+=1
     else:outside+=1
  for n in range(-200,201):
   for d in tuple(range(-30,0))+tuple(range(1,31)):
    expected=ratio(n,d,Intent.EXACT)
    if expected.status=='answer':
     signed+=1
     self.assertEqual(guard(n,d,Intent.EXACT,expected.value).status,'point_value_validated')
  self.assertEqual((eligible,false_refusal,false_accept,unknown,outside,signed),(18909,0,0,6030,5211,3216))

if __name__=='__main__':unittest.main()
