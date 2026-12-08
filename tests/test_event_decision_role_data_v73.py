import unittest
from collections import Counter

import vm_event_decision_role_data_v73 as data


class DecisionRoleV73(unittest.TestCase):
    def test_balanced_status_goals_and_layouts(self):
        r=data.training_rows(37)
        self.assertEqual(len(r),432)
        self.assertEqual(Counter(x['goal_role'] for x in r),{0:144,1:144,2:144})
        self.assertEqual(Counter(x['operation'] for x in r),{'add':144,'sub':144,'mul':144})
        self.assertEqual(Counter(x['provenance']['printed_option_roles'].index('accepted') for x in r[::2]),{0:72,1:72,2:72})
        for a,b in zip(r[::2],r[1::2],strict=True):
            self.assertTrue(data.validate_pair(a,b))

    def test_wrong_role_or_pointer_is_refused(self):
        a,b=data.training_rows(83,18)[:2]
        with self.assertRaises(ValueError):
            data.validate_pair(dict(a,final_number_index=42),b)
        with self.assertRaises(ValueError):
            data.validate_pair(dict(a,event_roles=[-1]*5),b)

    def test_dev_same_contract_distinct_examples(self):
        a=data.training_rows(37,18)
        b=data.development_rows(937,18)
        self.assertFalse({x['prompt'] for x in a}&{x['prompt'] for x in b})
        self.assertTrue(data.validate_pair(*b[:2]))
