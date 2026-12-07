import unittest
from narrative_ambiguity import run,calculate,compile_story


class AmbiguousLedger(unittest.TestCase):
    def test_observation_changes_ambiguous_to_unique(self):
        p="Mira started with 9 grams. Tova started with 6 grams. One of Mira and Tova gave 4 grams to the other."
        q="What is the final amount for Mira in grams?"
        self.assertEqual(run(p,q).values,(5,13))
        self.assertEqual(run(p+" At review, Tova held 2 grams.",q).values,(13,))
        self.assertEqual(run(p+" At review, Tova held 3 grams.",q).status,"inconsistent")

    def test_budget_does_not_invent_a_single_value(self):
        p="Mira started with 9 grams. Tova started with 6 grams. One of Mira and Tova gave 4 grams to the other."
        q="What is the final amount for Mira in grams?"
        self.assertEqual(calculate(*compile_story(p,q),cap=1).status,"resource_bound")

    def test_semantic_projection_reduces_expired_state(self):
        from narrative_ambiguity import Step,factored
        steps=[Step("anchor",str(i),10,"mass") for i in range(5)]
        steps.extend(Step("either",str(j),2,"mass",str(j+1)) for j in range(4))
        s=calculate(steps,"4",cap=8)
        p=calculate(steps,"4",cap=8,project=True)
        self.assertEqual(s.status,"resource_bound")
        self.assertEqual(p.values,(8,12))
        self.assertEqual(factored(steps,"4",cap=8).values,p.values)
