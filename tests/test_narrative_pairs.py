import unittest
from narrative_ambiguity import compile_story
from narrative_pairs import paired,policy


class Paired(unittest.TestCase):
    def test_both_directions_jointly_constrained(self):
        t=("Mira started with 5 grams. Tova started with 5 grams. "
           "One of Mira and Tova gave 4 grams to the other. "
           "One of Mira and Tova gave 4 grams to the other.")
        p=paired(*compile_story(t,"What is the final amount for Mira in grams?"))
        self.assertEqual(p.possible,(5,))
        self.assertEqual(p.joint[0][2],((),(5,),(5,),()))
        self.assertIsNone(policy(p,"optimal")[1])

    def test_declared_cost_avoids_unavailable_question(self):
        from narrative_pairs import PairAnswers,budgeted_policy
        p=PairAnswers("complete",(1,2,3,4),((1,2,((1,),(2,),(3,),(4,))),))
        self.assertEqual(budgeted_policy(p,{1:4,2:2},3)[:3],(2,2,2))
        self.assertEqual(budgeted_policy(p,{1:4,2:4},3)[:3],(4,0,None))
