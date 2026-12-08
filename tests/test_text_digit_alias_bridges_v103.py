import unittest

from vm_text_digit_alias_bridges_v103 import batch, audit
from vm_text_digit_group_twins_v101 import MARKER, batch as v101


class AliasBridgeTest(unittest.TestCase):
    def test_draws_numerals_and_treatment(self):
        seed,step,n=37,1,24
        base=v101(seed,step,n)
        got=[batch(seed,step,n,a) for a in ('active','control')]
        self.assertEqual([r['id'] for r in base],[r['id'] for r in got[0]])
        self.assertEqual(sum(r['query_uses_alias'] for r in got[0]),12)
        self.assertEqual(sum(r['query_uses_alias'] for r in got[1]),0)
        for a,b,c in zip(*got,base,strict=True):
            self.assertTrue(a['prompt'].partition(MARKER)[0].startswith(c['prompt'].partition(MARKER)[0]))
            self.assertEqual(a['prompt'].partition(MARKER)[0],b['prompt'].partition(MARKER)[0])
            for k in ('values','eligible','answer_index','intent','pair_id'):
                self.assertEqual(a[k],b[k]);self.assertEqual(a[k],c[k])

    def test_scope_and_output_hash(self):
        a=audit(83,steps=2)
        self.assertEqual(a['counts']['different_prompt_rows'],24)
        self.assertNotEqual(*a['paired_schedule_sha256'])
