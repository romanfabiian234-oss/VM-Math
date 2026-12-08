import json
from pathlib import Path
import unittest

from train_fraction_focus import checksums
from train_fraction_question_diversity import freeze_panels,pack


class QueryDiversityTest(unittest.TestCase):
    def test_counterfactual_packets_preserve_story_and_label_seals(self):
        d=freeze_panels()
        for key in ("unseen_signed_twins","negated_operation_twins"):
            rows=d[key]
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a[0].split(" <break> ")[0],b[0].split(" <break> ")[0])
                self.assertNotEqual(a[0],b[0])
                if key=="unseen_signed_twins":self.assertEqual(a[2],b[2][::-1])
                else:self.assertNotEqual(a[1],b[1])
        known=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-question-diversity-seal.json").read_text())
        self.assertEqual({k:checksums(x) for k,x in d.items()},known)
        self.assertEqual(pack([r[:3] for r in d["both_new"]])[0].shape[0],768)
