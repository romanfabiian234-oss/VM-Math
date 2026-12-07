import unittest
from fractions import Fraction as Q
from demo_question import choose


class DemoQuestionTest(unittest.TestCase):
    def test_does_not_ask_when_target_is_invariant(self):
        ops=('multiply','divide')
        self.assertIsNone(choose(ops,((2,3),),dict(multiply=Q(7),divide=Q(7))))
        self.assertEqual(choose(ops,((2,3),),dict(multiply=Q(7),divide=Q(7)),
                                objective='identity'),(Q(2),Q(3)))

    def test_valid_query_check_and_minimax(self):
        ops=('multiply','divide')
        self.assertEqual(choose(ops,((0,0),(2,1),(2,3)),dict(multiply=Q(2),divide=Q(3))),(Q(2),Q(3)))
