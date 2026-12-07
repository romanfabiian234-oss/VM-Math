import unittest
from narrative_ambiguity import compile_story
from narrative_ask import tagged,pick_question


class Clarify(unittest.TestCase):
    def test_useful_clarification_targets_only_live_ambiguity(self):
        text=("Mira started with 8 grams. Tova started with 9 grams. "
              "Vania started with 7 grams. Pavel started with 5 grams. "
              "One of Mira and Tova gave 3 grams to the other. "
              "One of Vania and Pavel gave 3 grams to the other.")
        a=tagged(*compile_story(text,"What is the final amount for Mira in grams?"))
        self.assertEqual(a.possible,(5,11))
        self.assertEqual(pick_question(a),4)
