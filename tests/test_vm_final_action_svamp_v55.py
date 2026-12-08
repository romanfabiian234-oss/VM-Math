"""Focused structural checks; never load the external corpus during tests."""
import unittest

import vm_final_action_svamp_v55 as adapter


def fixture(text,plan,intermediate,answer):
    tokens=list(adapter.TOKEN.finditer(text.lower()))
    nums=[(j,m) for j,m in enumerate(tokens) if m.group().isascii() and m.group().isdigit()]
    return dict(id="smoke",text=text,depth=2,plan=plan,intermediate=intermediate,answer=answer,
                numeric_token_indices=[j for j,_ in nums],
                numeric_char_spans=[m.span() for _,m in nums])


class FinalActionSVAMPTest(unittest.TestCase):
    def test_exact_pinned_shape_keeps_raw_unchanged(self):
        x=fixture("Jo had 7. She found 5 and gave 2 away. How many?",
                  [0,"+",1,"-",2],12,10)
        reason,y=adapter._convert(x)
        assert reason is None
        assert y==dict(id="smoke",prompt=x["text"],prefix_value=12,final_number_index=2,
                       operation="sub",prefix_is_left=True,expected=10,depth=2)


    def test_both_printed_prefix_forms_rejected(self):
        x=fixture("Jo had 6, lost 2, and found 4. How many?",[0,"-",1,"+",2],4,8)
        assert adapter._convert(x)==("prefix_equals_visible_decimal",None)
        y=fixture("Jo had 7. She worked a dozen hours, found 5 and gave 2 away.",
                  [0,"+",1,"-",2],12,10)
        assert adapter._convert(y)==("prefix_spelled_in_prompt",None)


    def test_offline_mismatch_is_error(self):
        x=fixture("Jo had 7. She found 5 and gave 2 away.",[0,"+",1,"-",2],12,11)
        with self.assertRaisesRegex(ValueError,"replay mismatch"):
            adapter._convert(x)
