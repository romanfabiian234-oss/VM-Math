import unittest
from collections import Counter

from vm_paired_final_goal_data_v61 import training_rows,development_rows,validate_pair


class GoalPairV61(unittest.TestCase):
    def test_main_train_pair_balance(self):
        rows=training_rows(37)
        self.assertEqual(len(rows),432)
        self.assertEqual(Counter(r['operation'] for r in rows),{'add':144,'sub':144,'mul':144})
        self.assertEqual(Counter(r['prefix_is_left'] for r in rows if r['operation']=='sub'),{True:72,False:72})
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertTrue(validate_pair(a,b))
            self.assertNotIn(a['provenance']['body_referent'].lower(),a['question'].lower())

    def test_wrong_index_or_body_refused(self):
        a,b=training_rows(83,24)[:2]
        with self.assertRaises(ValueError):
            validate_pair(dict(a,final_number_index=99),b)
        with self.assertRaises(ValueError):
            validate_pair(dict(a,body=a['body']+' Extra sentence.'),b)

    def test_dev_source_disjoint(self):
        a=training_rows(37,24)
        b=development_rows(937,24)
        self.assertFalse({x['prompt'] for x in a}&{x['prompt'] for x in b})
        for u,v in zip(b[::2],b[1::2],strict=True):
            self.assertTrue(validate_pair(u,v))
