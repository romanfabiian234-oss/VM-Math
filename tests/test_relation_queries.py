from collections import Counter, defaultdict
import unittest

import numpy as np
from relation_queries import evaluate, feature, label, parse, subset


class RelationTests(unittest.TestCase):
    def test_counterfactuals_share_words_and_values_but_not_direction(self):
        groups=defaultdict(list)
        for case in subset("test"):
            if len(case.gold)==2:
                groups[case.group].append(case)
        self.assertEqual(len(groups),18)
        for x,y in groups.values():
            self.assertEqual(x.values,y.values)
            self.assertEqual(x.gold,y.gold[::-1])
            self.assertEqual(Counter(x.question.split()),Counter(y.question.split()))
            self.assertTrue(np.array_equal(feature(x.question,"bag"),feature(y.question,"bag")))
            self.assertTrue(np.array_equal(feature(x.question,"pointer"),feature(y.question,"pointer")))
            self.assertEqual(label(x,"pointer"),label(y,"pointer"))
            self.assertEqual(parse(x.question),parse(y.question)[::-1])
            a,b=x.gold
            self.assertNotEqual(x.values[a]-x.values[b],y.values[b]-y.values[a])

    def test_evaluation_requires_both_answers(self):
        c=subset("test")
        oracle={x.question:x.gold for x in c}
        self.assertEqual(evaluate(c,oracle.get)["contrast_both"],18)
        empty=evaluate(c,lambda _:None)
        self.assertEqual(empty["missed"],42)
        self.assertEqual(empty["contrast_both"],0)
