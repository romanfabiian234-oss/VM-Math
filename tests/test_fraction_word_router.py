import json
from pathlib import Path
import unittest

from audit_fraction_author_holdout import annotate,numeric_encoding,score
from train_fraction_word_router import hashes,seal


class WordRouterTests(unittest.TestCase):
    def test_reverse_pairs_have_the_same_unchanged_story(self):
        d=seal()
        for a,b in zip(d["reversed_twins"][::2],d["reversed_twins"][1::2]):
            self.assertEqual(a[0].split(" <break> ")[0],b[0].split(" <break> ")[0])
            self.assertNotEqual(a[0],b[0])
            self.assertEqual(a[2],b[2][::-1])
        expect=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-word-router-seal.json").read_text())
        self.assertEqual({k:hashes(x) for k,x in d.items()},expect)

    def test_numeric_masks_do_not_contain_values_and_are_source_ordered(self):
        r={"story":"Lin has 2 1/3 feet; Ana has 4/10 feet.","question":"How much more did Ana have?","names":["Lin","Ana"]}
        w,q=annotate(r)
        self.assertIn("<a> has <q0>",w)
        self.assertIn("<b> has <q1>",w)
        self.assertIn("did <b>",w)
        self.assertEqual(q,["2 1/3","4/10"])
        self.assertEqual(str(numeric_encoding(q[0])),"7/3")

    def test_wrong_role_even_if_numeric_value_matches_does_not_count(self):
        arrived=[{"id":"C","operation":"subtract","roles":[1,0],"status":"ok","result":"0"}]
        keys={"C":{"op":"subtract","roles":[0,1],"result":"0","source_group":"fake"}}
        self.assertEqual(score(arrived,keys)["full"],0)
