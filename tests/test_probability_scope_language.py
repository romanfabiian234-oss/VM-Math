import unittest
import numpy as np

from probability_scope import episodes,feature
from probability_scope_pairs import BEYOND,TRAIN,feat,recast


class ProbabilityScopeLanguageTest(unittest.TestCase):
    def test_recasting_does_not_change_evidence_or_value(self):
        inputs=list(episodes('near',20,41719))
        for old,new in zip(inputs,recast(inputs,BEYOND),strict=True):
            self.assertEqual(old[2:],new[2:])
            self.assertNotEqual(new[-2],new[-1])
        self.assertFalse(set(TRAIN)&set(BEYOND))

    def test_identical_words_reverse_meaning(self):
        x='We need conditional rather than unconditional chance for 21 on the count 3.'
        y='We need unconditional rather than conditional chance for 21 on the count 3.'
        self.assertTrue(np.array_equal(feature(x,'bag'),feature(y,'bag')))
        self.assertFalse(np.array_equal(feat(x,True)[-4:],feat(y,True)[-4:]))
