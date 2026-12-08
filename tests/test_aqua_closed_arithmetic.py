import unittest
from screen_aqua_closed_arithmetic import check,verify


class ClosedAquaScreenTests(unittest.TestCase):
    def setUp(self):
        self.base=dict(question="There were 11 red books and 26 blue books on a shelf. How many books were there?",
                       options=["A)32","B)33","C)34","D)37","E)38"],correct="D",
                       rationale="11+26=37\nThe last span matches the total.")

    def test_choices_offline_and_explicit_trace(self):
        q=self.base
        g=verify(q,check(q["question"]))
        self.assertEqual((g["answer"],g["steps"],g["root"]),(37,1,"add"))
        q=dict(q,rationale="11+25=36")
        with self.assertRaises(ValueError):verify(q,check(q["question"]))

    def test_wrong_answer_and_chained_annotation(self):
        q=dict(self.base,correct="A")
        with self.assertRaises(ValueError):verify(q,check(q["question"]))
        q=dict(self.base,rationale="(11+26)=37=38")
        with self.assertRaises(ValueError):verify(q,check(q["question"]))
