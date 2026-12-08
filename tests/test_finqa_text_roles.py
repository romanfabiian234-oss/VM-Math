import unittest
from fractions import Fraction
from screen_finqa_text_roles import provenance,source,verified


class FinQATextRolesTests(unittest.TestCase):
    def test_source_and_support_must_resolve(self):
        raw={"id":"ABC/2000/page_11.pdf-2","pre_text":["Cost 12 dollars. Sales were 17 dollars."],
            "post_text":["This row is after the table."],"qa":{"question":"What was the difference?",
            "gold_inds":{"text_0":"Cost 12 dollars. Sales were 17 dollars."},
            "program":"subtract(17, 12)","exe_ans":5}}
        self.assertEqual(source(raw),("ABC","2000"))
        err,row=provenance(raw)
        self.assertIsNone(err)
        err,out=verified(raw,row)
        self.assertIsNone(err)
        self.assertEqual(Fraction(out["answer"]),5)
        self.assertEqual(out["quantity_roles"],2)
        raw["qa"]["gold_inds"]["text_0"]="Unverified 24."
        self.assertEqual(provenance(raw)[0],"indexed_text_differs")
        raw["qa"]["gold_inds"]={"table_0":"Would give numbers"}
        self.assertEqual(provenance(raw)[0],"has_table_or_no_support")

    def test_reject_duplicates_implicit_and_wrong_direction(self):
        row={"context":"The west door has 15 panels. The east door has 12 panels.",
             "question":"What is the extra west count?"}
        for p,e in (
                ("subtract(15, const_12)","implicit_or_unsupported_literal"),
                ("subtract(12, 15)","different_archive_target")):
            raw={"qa":{"program":p,"exe_ans":3}}
            self.assertEqual(verified(raw,row)[0],e)
