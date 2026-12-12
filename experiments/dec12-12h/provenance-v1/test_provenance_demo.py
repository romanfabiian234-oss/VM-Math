import unittest
from fractions import Fraction
from provenance_demo import CASES,numeric_resolve,replay,occurrence_pairs,demonstrations
class NumericProvenanceTests(unittest.TestCase):
 def test_correct_original_arithmetic(self):
  for c in CASES:self.assertEqual(replay(c['values'],numeric_resolve(c['values'],c['steps'])),c['original_semantic'])
 def test_wrong_duration_role(self):
  c=CASES[0];g=numeric_resolve(c['values'],c['steps']);self.assertEqual(occurrence_pairs(g)[0,1],(2,0));self.assertEqual(replay(c['changed'],g),52);self.assertEqual((10+4)*3,42)
 def test_false_distractor_dependency(self):
  c=CASES[1];g=numeric_resolve(c['values'],c['steps']);self.assertEqual(occurrence_pairs(g)[1,2],(2,0));self.assertEqual(replay(c['changed'],g),5);self.assertEqual(Fraction(20,200)*100,10)
 def test_duplicate_origins_refused(self):
  with self.assertRaises(ValueError):numeric_resolve(('3','3'),('3+1=4',))
 def test_invalid_equation_refused(self):
  with self.assertRaises(ValueError):numeric_resolve(('2','3'),('2+3=6',))
 def test_nonarithmetic_ast_refused(self):
  for expr in('f(2)=2','2**3=8','-2+3=1'):
   with self.assertRaises(ValueError):numeric_resolve(('2','3'),(expr,))
 def test_report(self):self.assertEqual(len(demonstrations()),2)
if __name__=='__main__':unittest.main()
