"""V84 matched training substitutions must preserve scope, not labels."""
import unittest
from train_neural_dag_wider_v84 import verify_match


def row(i,ceiling,op="+",width=3):
    return {"id":i,"path":[{"op":"+"},{"op":op}],"numeric_token_indices":list(range(width)),
            "provenance":{"max_visible_or_trace":ceiling}}


class WiderDagTrainerTests(unittest.TestCase):
    def test_anchor_and_genuine_wider_count(self):
        narrow=[row("anchor",120)]
        wide=[*narrow,row("new",241),row("wider-inventory",441,width=4)]
        self.assertEqual(verify_match([0,0,0],[0,1,2],narrow,wide),
                         dict(total=3,anchor=1,new=2,new_same_width=1,new_same_operator_sequence=2))

    def test_invalid_substitution_refuses(self):
        narrow=[row("a",120)]
        with self.assertRaisesRegex(ValueError,"final operator"):
            verify_match([0],[0],narrow,[row("b",200,"-")])
        with self.assertRaisesRegex(ValueError,"truly outside"):
            verify_match([0],[0],narrow,[row("b",121)])
        with self.assertRaisesRegex(ValueError,"rows per batch"):
            verify_match([0],[0,0],narrow,narrow)


if __name__=="__main__":
    unittest.main()
