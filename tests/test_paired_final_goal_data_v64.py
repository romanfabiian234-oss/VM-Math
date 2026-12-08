import unittest
from collections import Counter

import vm_paired_final_goal_data_v61 as base
from vm_paired_final_goal_data_v64 import _digit_token_inventory, training_rows


class GoalPairsV64(unittest.TestCase):
    def test_counterbalanced_with_unchanged_targets(self):
        before=base.training_rows(37)
        after=training_rows(37)
        self.assertEqual(len(after),432)
        for a,b in zip(before,after,strict=True):
            for k in ('id','parent','prefix_value','operation','op','prefix_is_left','final_number_index','expected','depth'):
                self.assertEqual(a[k],b[k])
            self.assertNotEqual(a['prompt'],b['prompt'])
            self.assertEqual(_digit_token_inventory(a['prompt']),_digit_token_inventory(b['prompt']))
        histogram=Counter((r['operation'],r['family']) for r in after[::2])
        self.assertEqual(len(histogram),18)
        self.assertEqual(set(histogram.values()),{12})
        side=Counter((r['prefix_is_left'],r['family']) for r in after[::2] if r['operation']=='sub')
        self.assertEqual(len(side),12)
        self.assertEqual(set(side.values()),{6})
        for a,b in zip(after[::2],after[1::2],strict=True):
            self.assertTrue(base.validate_pair(a,b))

    def test_reproducible_across_calls_and_label_preserving_other_seed(self):
        one=training_rows(83,24)
        self.assertEqual(one,training_rows(83,24))
        self.assertEqual([r['expected'] for r in one],[r['expected'] for r in base.training_rows(83,24)])
