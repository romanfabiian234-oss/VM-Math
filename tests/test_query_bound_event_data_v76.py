from collections import Counter
import re
import unittest

from vm_query_bound_event_data_v76 import training_rows, audit
from vm_event_decision_role_data_v73 import validate_pair


class V76QueryBoundDataTest(unittest.TestCase):
    def test_preserves_source_and_balances_foils(self):
        for seed in (37,83):
            a = audit(seed)
            self.assertEqual(a['obsolete_local_status_foil_count'],648)
            self.assertEqual(a['draft_shifts'],{1:108,2:108})
            self.assertEqual(Counter(a['roster_orders'].values()),{36:6})

    def test_draft_and_final_roles_differ(self):
        rows = training_rows(37,18)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertTrue(validate_pair(a,b))
            body, roster = a['body'].split('The final decision replaced the draft: ')
            self.assertEqual(len(re.findall(r'\d+',body)),5)
            self.assertNotRegex(roster,r'\d')
            matches = re.findall(r'(?:(\w+) was draft-marked |Draft (\w+) \()',body)
            self.assertEqual(len(matches),3)
            for name,local in matches:
                self.assertRegex(roster,rf'\b{name or local}\b was ')
            self.assertNotEqual(a['goal_role'],b['goal_role'])
