import unittest
from fractions import Fraction

from audit_mathqa_corpus import candidate,choice,extract_formula


class SourceProgramTest(unittest.TestCase):
    def test_replays_only_visible_numbers_and_not_future_result(self):
        n=[Fraction(i) for i in (6,9,5)]
        self.assertEqual(extract_formula("multiply(n0,n1)|subtract(#0,n2)|",n,[0,1,2])[0],49)
        for formula,reason in (
                ("add(n0,const_1)|subtract(#0,n2)","implicit_constant"),
                ("add(n0,#0)|subtract(#0,n2)","bad_operand_reference"),
                ("divide(n0,n1)|subtract(#0,n2)","register_out_of_scope")):
            with self.subTest(formula=formula),self.assertRaisesRegex(ValueError,reason):
                extract_formula(formula,n,[0,1,2])

    def test_refuses_ambiguous_or_mismatched_answer(self):
        with self.assertRaisesRegex(ValueError,"duplicate_answer"):
            choice("a ) 49 , b ) 49 , c ) 51 , d ) 50 , e ) 41","a")
        case=dict(Problem="Visitors fill 6 rows of 9 seats, but 5 guests leave. How many guests are still seated?",
                  linear_formula="multiply(n0,n1)|subtract(#0,n2)",options="a ) 49 , b ) 48 , c ) 51 , d ) 50 , e ) 41",
                  correct="a")
        self.assertEqual(candidate(case)[1],49)
        with self.assertRaisesRegex(ValueError,"mapping_mismatch"):
            candidate(dict(case,correct="b"))
