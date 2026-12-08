from collections import Counter
import re
from unittest import TestCase

from vm_dag_counterbalanced_pairs_v87 import training_rows, verify_pair


class RoleSwapTests(TestCase):
    def test_resources_and_semantic_role(self):
        for seed in (37,83):
            r=training_rows(seed)
            self.assertEqual(len(r),432)
            self.assertEqual(Counter(len(x['path']) for x in r),{2:144,3:144,4:144})
            for a,b in zip(r[::2],r[1::2],strict=True):
                self.assertTrue(verify_pair(a,b))
                for x in (a,b):
                    text=x['prompt']
                    active=re.search(r'used the ([a-z]+) line for',text)[1]
                    value=int(re.search(rf'the {active} line showed ([0-9]+)',text)[1])
                    ref=x['path'][x['changed_step']]['right']
                    self.assertEqual(ref[0],'raw')
                    z,w=x['numeric_char_spans'][ref[1]]
                    self.assertEqual(value,int(text[z:w]))
