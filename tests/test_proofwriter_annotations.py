import unittest
from proofwriter_formal import parse_fact,parse_rule,closure_ref
from proofwriter_owa import decide


class ProofWriterAnnotationTest(unittest.TestCase):
    def test_formal_rules_use_open_world_and_signs(self):
        f=parse_fact('("Ona" "is" "rough" "+")')
        rule=parse_rule('((("someone" "is" "rough" "+")) -> ("someone" "is" "nice" "-"))')
        q=parse_fact('("Ona" "is" "nice" "+")')
        self.assertEqual(decide(closure_ref((f,),(rule,),(q,)),q),'refuted')
        self.assertEqual(decide(closure_ref((),(rule,),(q,)),q),'unknown')

    def test_structured_annotation_never_evaluates_code(self):
        with self.assertRaises(ValueError):
            parse_fact('unknown tokens or extra parentheses')
