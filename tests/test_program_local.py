import unittest

from program_local import execute,oracle,panels
from program_roles import HOLDOUT, TRAIN_VARIANTS, feature, recast


class ComposedProgramTest(unittest.TestCase):
    def test_forward_reverse_control_over_long_sequences(self):
        for mode in ('near','far','contrast'):
            for sample in panels(mode,32,761742,15):
                expected=oracle(sample.start,sample.moves)
                self.assertEqual(execute(sample.start,sample.moves,[x[-1] for x in sample.moves]),expected)

    def test_counterfactual_language_does_not_change_numbers_or_targets(self):
        episodes=list(panels('train',20,38061,5))
        for old,new in zip(episodes,recast(episodes,TRAIN_VARIANTS),strict=True):
            self.assertEqual(old.start,new.start)
            self.assertEqual(old.query,new.query)
            self.assertEqual([v[1:] for v in old.moves],[v[1:] for v in new.moves])
        self.assertTrue({x for group in HOLDOUT for x in group}.isdisjoint(
                         {x for group in TRAIN_VARIANTS for x in group}))

    def test_to_number_and_to_field_are_distinct(self):
        a=feature('Take tally up to 7.','tally',True)
        b=feature('Add 7 to tally.','tally',True)
        self.assertFalse((a[-14:]==b[-14:]).all())
