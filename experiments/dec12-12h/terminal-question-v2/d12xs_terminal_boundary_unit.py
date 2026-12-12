"""Additional full-run, Unicode and input-margin controls for terminal normalizer v2."""
import unittest
from d12xs_terminal_canonical_v2 import canonicalize
class TerminalBoundaryTests(unittest.TestCase):
 def test_full_mixed_runs(self):
  for tail in('?!??','.??','? ! ??','??.??','!? ?','...??','?\n!\t??'):
   s='There are 3 and 5'+tail
   self.assertEqual(canonicalize(s),s)
 def test_unicode(self):
  for s in('There are 3 and 5？？','There are ３ and ５？？','What is 3 plus 5？','Why 3？?'):
   self.assertEqual(canonicalize(s),s)
  self.assertEqual(canonicalize('There are ３ and ５??'),'There are ３ and ５?')
 def test_margin(self):
  s='a'*2046+'??';self.assertEqual(len(s),2048);self.assertEqual(canonicalize(s),'a'*2046+'?')
  with self.assertRaises(ValueError):canonicalize('a'*2047+'??')
 def test_ascii_whitespace(self):
  for gap in(' ','\t','\n','\r','\r\n'):
   self.assertEqual(canonicalize('A 3 and 5?'+gap+'?'+gap),'A 3 and 5?')
if __name__=='__main__':unittest.main()
