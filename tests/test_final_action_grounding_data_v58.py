import unittest

from vm_final_action_grounding_data_v58 import MAX_CLAUSE_TOKENS,numeral_clause_map


class ClauseMapV58(unittest.TestCase):
    def test_original_positions_and_question_kind(self):
        text='The first tray has 14 items; the other has 6. What if there are 3 more?'
        rows=numeral_clause_map(text)
        self.assertEqual([r['segment_kind'] for r in rows],['statement','statement','question'])
        self.assertEqual([text[r['numeral_char_start']:r['numeral_char_end']] for r in rows],['14','6','3'])
        for r in rows:
            self.assertLessEqual(r['token_start'],r['numeral_token_index'])
            self.assertLess(r['numeral_token_index'],r['token_end'])
            self.assertLessEqual(r['char_start'],r['numeral_char_start'])
            self.assertGreaterEqual(r['char_end'],r['numeral_char_end'])

    def test_list_isolation_falls_back(self):
        a,b,c=numeral_clause_map('The bins held 7, 8, and 9 washers.')
        self.assertTrue(b['fallback_to_sentence'])
        self.assertGreaterEqual(b['clause_numeric_count'],2)
        self.assertFalse(a['fallback_to_sentence'])
        self.assertFalse(c['fallback_to_sentence'])

    def test_bounded_long_clause_and_unterminated_segment(self):
        text=' '.join(['token']*40+['19']+['token']*40)
        r=numeral_clause_map(text)[0]
        self.assertEqual(r['segment_kind'],'unknown')
        self.assertEqual(r['token_end']-r['token_start'],MAX_CLAUSE_TOKENS)
        self.assertTrue(r['truncated_for_radius'])

    def test_no_numeric_slot_refuses(self):
        with self.assertRaises(ValueError):
            numeral_clause_map('A short statement without numbers.')
