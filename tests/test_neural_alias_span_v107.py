import unittest

import torch

from neural_alias_span_v107 import corpus, evaluate, feature_rows


def story(a='Finch', b='Wren'):
    return (
        'The Iron Ridge shelf held 3 lamps. The Gold Hill rack held 9 bulbs. '
        f'The notes call Iron Ridge {a} and after checking the bins we write {b} for Gold Hill. '
        'Question: What was the smallest count under Finch?'
    )


class AliasSpan(unittest.TestCase):
    def test_local_representation_distinguishes_merged_definition(self):
        first, second = feature_rows(story(), True)
        self.assertGreater(first[1], second[1])
        a, b = feature_rows(story(), False)
        self.assertEqual(a, b)

    def test_swapping_definitions_reverses_nearest_evidence(self):
        first, second = feature_rows(story('Wren', 'Finch'), True)
        self.assertLess(first[1], second[1])

    def test_preposition_can_mask_nearer_alias(self):
        a, b = feature_rows(story().replace("under Finch?", "for Finch?"), True)
        self.assertEqual(a, b)  # Diagnostic limitation: “for” makes a spurious connection.

    def test_filter_removes_spurious_preposition(self):
        a, b = feature_rows(story().replace("under Finch?", "for Finch?"), True, True)
        self.assertGreater(a[1], b[1])

    def test_missing_bridge_has_zero_features(self):
        self.assertEqual(feature_rows('One rail contains 55 nails. Question: How many nails?', True),
                         [[0.] * 6])

    def test_shared_items_support_exact_and_strict_metrics(self):
        rows = [dict(prompt=story(), pair_id='pair', eligible=[True, False]),
                dict(prompt=story('Wren', 'Finch'), pair_id='pair', eligible=[False, True])]
        features, target = corpus(rows, True)
        self.assertEqual(tuple(features.shape), (4,6))
        self.assertEqual(target.tolist(), [1.,0.,0.,1.])
        score = lambda x: x[:,1] - x[:,1].mean()
        result = evaluate(rows, score, True)
        self.assertEqual(result['both_exact_groups'], 1)
        self.assertEqual(result['both_separable'], 1)
        self.assertEqual(evaluate(rows, score, False)['both_separable'], 0)


if __name__ == '__main__':
    unittest.main()
