from unittest import TestCase
from audit_neural_text_alias_clause_scope_v105 import rearrange

class ClauseProbe(TestCase):
    def test_changes_boundary_only_after_common_reordering(self):
        text='One report says 2. Leaf names the North Hall collection. A curator kept copies. Wave names the South Hall collection. A report for South Hall says 3. Which count was largest for Leaf?'
        a,b=(rearrange(text,k) for k in ('split','merged'))
        self.assertEqual(a.replace('collection. Wave names','collection and Wave names',1),b)
        self.assertTrue(a.endswith('Which count was largest for Leaf?'))
        self.assertLess(a.index('Wave'),a.index('A curator'))
