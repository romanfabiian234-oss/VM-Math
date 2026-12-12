"""No corpus, models or numerical library. Run: python -m unittest d12xs_conditional_equal_test"""
import itertools,unittest
import conditional_equal as C
class EqualityContract(unittest.TestCase):
 def test_numeric_coincidence_not_a_predicate(self):
  p=(0,1,2,1,0);q=(1,0,2,1,0)
  self.assertFalse(C.accepts(q,p,(4,4,9)))
  self.assertTrue(C.accepts(q,p,(4,4,9),(0,1)))
 def test_correct_predicate_identity_not_all_equal_values(self):
  p=(0,1,2,1,0);q=(1,0,2,1,0)
  self.assertTrue(C.accepts(q,p,(4,4,4),(0,1)))
  self.assertFalse(C.accepts(q,p,(4,4,4),(0,2)))
 def test_exact_division_hole_preserved(self):
  p=(0,1,2,3,2);q=(0,2,1,2,3)
  self.assertFalse(C.accepts(q,p,(2,2,7)))
  self.assertTrue(C.accepts(q,p,(2,2,7),(0,1)))
  self.assertIsNone(C.evaluate(p,(1,2,2)));self.assertEqual(C.evaluate(q,(1,2,2)),1)
 def test_syntax_aliases_accepted(self):
  self.assertTrue(C.accepts((1,0,2,0,2),(0,1,2,0,2),(4,4,9)))
 def test_no_answer_is_not_correct_answer(self):
  p=(0,1,2,0,0);self.assertFalse(C.accepts(None,p,(1,2,3)))
  with self.assertRaises(ValueError):C.accepts((0,1,2,1,5),(0,1,2,1,5),(2,2,7),(0,1))
 def test_invalid_contract_refused(self):
  p=(0,1,2,0,0)
  for eq in((0,0),(0,3),(True,1),None,(),(0,1,2)):
   if eq is None:continue
   with self.subTest(eq=eq),self.assertRaises(ValueError):C.key(p,eq)
  with self.assertRaises(ValueError):C.accepts(p,p,(4,5,9),(0,1))
  with self.assertRaises(ValueError):C.evaluate(p,(True,2,3))
  with self.assertRaises(ValueError):C.evaluate(p,(1.,2,3))
  with self.assertRaises(ValueError):C.lift((0,1,3,0,0),(0,1))
 def test_all_program_substitutions(self):
  for eq in itertools.combinations(range(3),2):
   other=next(i for i in range(3)if i not in eq)
   for p in C.E.plans():
    family,q=C.lift(p,eq)
    for a,b in itertools.product(range(-6,7),repeat=2):
     values=[0]*3;values[eq[0]]=values[eq[1]]=a;values[other]=b
     self.assertEqual(C.evaluate(p,values),C.V.evaluate(family,q,a,b))

class AdditionalBoundary(unittest.TestCase):
 def test_candidate_undefined_gold_defined(self):
  for eq in(None,(0,1)):
   self.assertFalse(C.accepts((0,1,2,1,5),(0,1,2,0,0),(2,2,7),eq))
 def test_gold_undefined_even_identical_prediction(self):
  for eq in(None,(0,1)):
   with self.assertRaises(ValueError):C.accepts((0,1,2,1,5),(0,1,2,1,5),(2,2,7),eq)
 def test_predicate_order_canonical(self):
  p=(0,1,2,1,0)
  self.assertEqual(C.key(p,(0,1)),C.key(p,(1,0)))
 def test_keys_prevent_cross_predicate_cache_merges(self):
  p=(0,1,2,0,0)
  self.assertNotEqual(C.key(p,(0,1)),C.key(p,(0,2)))
  self.assertNotEqual(C.key(p,(0,1)),C.E.key(p))
 def test_contradiction_not_rescued_by_same_program(self):
  p=(0,1,2,0,0)
  with self.assertRaises(ValueError):C.accepts(p,p,(4,5,9),(0,1))

if __name__=='__main__':unittest.main()
