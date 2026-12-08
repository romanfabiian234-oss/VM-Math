import unittest
from statement_subword import segments
from train_statement_subword import vocabulary,held


class StatementMorphTest(unittest.TestCase):
    def test_preserves_true_shared_forms_and_held_split(self):
        self.assertTrue(set(segments("aggregate","subword")) & set(segments("aggregation","subword")))
        self.assertNotIn("aggregation",vocabulary())
        self.assertEqual(len(held()),256)
