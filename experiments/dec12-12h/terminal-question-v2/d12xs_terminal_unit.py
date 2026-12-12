"""Portable standard-library regression tests: python -B -m unittest d12xs_terminal_unit."""
import unittest
from d12xs_terminal_canonical_v2 import canonicalize

class TerminalQuestionTests(unittest.TestCase):
 def test_identity(self):
  for x in('What is 3 plus 5?','There are 3 and 5.','Numbers 3, 5...','What 3?!','What 3?!??','What 3? ! ??','What 3... ??','What 3?? . ??','What 3? word ?','Numbers 3!!??','?'):
   with self.subTest(x=x):self.assertEqual(canonicalize(x),x)
 def test_positive(self):
  base='There are 3 red and 5 blue. How many in all?'
  for gap in('',' ','\t','\n','\r\n'):
   for count in range(2,41):
    for trailing in('',' ','\t\n'):
     x=base[:-1]+gap.join('?'*count)+trailing
     self.assertEqual(canonicalize(x),base);self.assertEqual(canonicalize(canonicalize(x)),base)
 def test_internal_stays(self):
  self.assertEqual(canonicalize('Why 3?? Then 5 and 7??'),'Why 3?? Then 5 and 7?')
 def test_signs_and_numbers_untouched(self):
  for lead in('-3 and 5','0.25 and 5','3/7 and 5','3,000 and 5','(3) and 5'):
   self.assertEqual(canonicalize(lead+'??'),lead+'?')
 def test_length_before_shrink(self):
  for bad in(None,False,1,'','?'*2049):
   with self.assertRaises(ValueError):canonicalize(bad)
  self.assertEqual(canonicalize('?'*2048),'?')
if __name__=='__main__':unittest.main()
