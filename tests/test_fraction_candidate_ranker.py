import json
from pathlib import Path
import unittest

import numpy as np

from train_fraction_candidate_ranker import NO,PROGRAMS,hold,seal,supervision


class CandidateRankerTest(unittest.TestCase):
    def test_intersection_filters_examples_without_changing_program(self):
        ambiguity=0
        for seed in (1,2,3):
            for tag in range(NO+1):
                a=supervision(tag,np.random.default_rng(seed),"single")
                b=supervision(tag,np.random.default_rng(seed),"intersection")
                self.assertTrue(a[tag] and b[tag])
                self.assertTrue(all(not y or x for x,y in zip(a,b)))
                self.assertEqual(sum(b),1)
                ambiguity+=sum(a)>1
        self.assertGreater(ambiguity,0)

    def test_roles_reversed_same_source_and_sealed(self):
        p=hold()
        for a,b in zip(p["reversed_slot_twins"][::2],p["reversed_slot_twins"][1::2]):
            self.assertEqual(a[0].split(" <break> ")[0],b[0].split(" <break> ")[0])
            self.assertEqual(PROGRAMS[a[1]][1:],PROGRAMS[b[1]][1:][::-1])
        root=Path(__file__).resolve().parents[1]
        expected=json.loads((root/"reports/neural-fraction-candidate-ranker-seal.json").read_text())
        self.assertEqual({k:seal(q) for k,q in p.items()},expected)
