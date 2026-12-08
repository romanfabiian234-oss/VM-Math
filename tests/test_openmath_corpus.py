import unittest

from audit_openmath_corpus import candidate, fragments
from neural_trace_corpus import Unresolved


class PublishedCorpusAuditTest(unittest.TestCase):
    def test_accepts_only_checked_math_delimiters(self):
        raw=r"$4 \times 5=20$ then \[20-3=17\] and $\left(1+2\right)=3$"
        self.assertEqual(list(fragments(raw)),[("4 * 5","20"),("20-3","17"),("(1+2)","3")])
        with self.assertRaisesRegex(Unresolved,"invalid_equation"):
            list(fragments(r"\(1+2=5\)"))

    def test_checks_every_equivalence(self):
        self.assertEqual(list(fragments("$4+2+6=6+6=12$")),[("4+2+6","12")])
        with self.assertRaisesRegex(Unresolved,"invalid_equation"):
            list(fragments("$4+2+6=5+6=12$"))
        self.assertEqual(list(fragments(r"\[24 \div \frac{6}{2}=8\]")),[("24 / (6/2)","8")])

    def test_candidate_revalidates_final_and_all_visible_operands(self):
        row=dict(problem="At the school fair, the math club rents 4 tables with 8 seats per table. Exactly 5 seats remain empty. How many seats are occupied?",
                 generated_solution=r"$4\times8=32$. $32-5=27$. \boxed{27}",expected_answer="27")
        self.assertEqual(candidate(row)[1],"27")
        with self.assertRaisesRegex(Unresolved,"unverified_model_final"):
            candidate(dict(row,expected_answer="28"))
        with self.assertRaisesRegex(Unresolved,"new_unexplained_operand"):
            candidate(dict(row,generated_solution=r"$4\times9=36$. $36-5=31$. \boxed{31}",expected_answer="31"))
