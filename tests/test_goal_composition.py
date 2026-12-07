import unittest
from goal_composition import hidden, pairs, parse, pointer, rule_phase, TEMPLATES


class GoalCompositionTest(unittest.TestCase):
    def test_distinct_answers_and_distractor_invariance(self):
        for data in pairs("far",11,12):
            a=parse(data.body)
            self.assertEqual(a,parse(data.perturbed))
            self.assertEqual(len({v for _,x in a for v in x}),9)
            for q,t,g in zip(data.questions,data.phases,data.gold,strict=True):
                i=pointer(q,a)
                self.assertEqual(i,data.owner)
                self.assertEqual(a[i][1][t],g)

    def test_hidden_crosses_each_factor(self):
        self.assertTrue(all(sum(hidden(i,t) for i in range(3))==1 for t in range(3)))
        self.assertTrue(all(sum(hidden(i,t) for t in range(3))==1 for i in range(3)))

    def test_template_split_and_ambiguous_input(self):
        sets=[{q for phase in v for q in phase} for v in TEMPLATES.values()]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        a=parse(pairs("dev",12,1)[0].body)
        self.assertIsNone(pointer("Compare "+a[0][0]+" and "+a[1][0],a))
        self.assertIsNone(rule_phase("Opening or final?"))
        self.assertIsNone(parse(pairs("dev",12,1)[0].body+" Strange event."))
