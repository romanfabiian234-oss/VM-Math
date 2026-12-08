import json
from pathlib import Path
import unittest

from train_fraction_focus import checksums,extend,freeze
from train_fraction_word_router import words


class FractionFocusTest(unittest.TestCase):
    def test_tail_never_changes_input_roles_or_focus_target(self):
        p=freeze()
        for a,b in zip(p["novel_instances:bare"],p["novel_instances:suffix"]):
            self.assertEqual(a[1:],b[1:])
            self.assertTrue(b[0].startswith(a[0]+" "))
            self.assertEqual(len(words(a[0])),b[3]+1)
        s=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-focus-seal.json").read_text())
        self.assertEqual({k:checksums(x) for k,x in p.items()},s)

    def test_added_second_question_is_not_math_question_label(self):
        t=extend(("a has <q0> and <q1>. <break> how much?",0,[0,1]),"Could you show your work?")
        self.assertEqual(words(t[0])[t[3]],"?")
        self.assertLess(t[3],len(words(t[0]))-1)
