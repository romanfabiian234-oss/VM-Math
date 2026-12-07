import unittest
from proofwriter_owa import parse_query,parse_theory
from proofwriter_why import Step,explain,replay


class ProofWriterWhyTest(unittest.TestCase):
    def test_proof_and_check_with_substitution(self):
        f,r=parse_theory('Erin is kind. All kind people are furry. All furry people are round.')
        a=parse_query('Erin is round.')
        s,x=explain(f,r,a)
        self.assertEqual(s,'proved')
        self.assertTrue(replay(f,r,a,x[0]))
        self.assertFalse(replay(f,r,a,tuple(reversed(x[0]))))
        self.assertFalse(replay(f,r,a,(Step(0,'noexistingentity'),Step(1,'noexistingentity'))))

    def test_unknown_does_not_create_proof(self):
        f,r=parse_theory('Erin is cold. All cold people are green.')
        self.assertEqual(explain(f,r,parse_query('Anne is green.')),('unknown',()))
