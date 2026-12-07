import unittest

import numpy as np
from clause_plan import CHOICES, numeric, panel, vector
from clause_scope import role_signals


class ClausePlanTest(unittest.TestCase):
    def test_exact_executor_agrees_on_correct_grounded_plan(self):
        for split in ('near','far','scope'):
            for c in panel(split,45,9807):
                ordered=tuple(c.roles[j] for j in c.order)
                self.assertIn(ordered,CHOICES)
                self.assertEqual(numeric(c,ordered),numeric(c,ordered,ref=True))

    def test_masked_values_and_fields_no_direct_role_leak(self):
        a=vector('The measured mass was 3.','mass','ordered')
        b=vector('The measured cost was 1234.','cost','ordered')
        self.assertTrue(np.array_equal(a,b))

    def test_scope_features_separate_equal_word_multisets(self):
        a='The mass is confirmed rather than requested.'
        b='The mass is requested rather than confirmed.'
        self.assertTrue(np.array_equal(role_signals(a,False),role_signals(b,False)))
        self.assertFalse(np.array_equal(role_signals(a,True),role_signals(b,True)))
