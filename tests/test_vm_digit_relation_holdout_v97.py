import unittest
from collections import Counter

from vm_digit_relation_holdout_v97 import (
    BUCKET_COUNTS,
    EQ,
    EVAL_WIDTHS,
    GT,
    LT,
    holdout,
    labels,
    reference_transition,
    transition_table,
)


class DecimalHoldoutTests(unittest.TestCase):
    def test_width_buckets_and_swap_symmetry(self):
        for w in EVAL_WIDTHS:
            with self.subTest(width=w):
                rows = holdout(w)
                self.assertEqual(rows, holdout(w))
                self.assertEqual(len(rows), 600)
                self.assertEqual(len({(r['left'], r['right']) for r in rows}), 600)
                self.assertEqual(Counter(r['bucket'] for r in rows), BUCKET_COUNTS)
                self.assertEqual(Counter(r['label'] for r in rows), {0: 200, 1: 200, 2: 200})
                by_id = {r['id']: r for r in rows}
                self.assertEqual(len(by_id), 600)
                for r in rows:
                    a, b = r['left'], r['right']
                    self.assertEqual(len(a), w)
                    self.assertEqual(len(b), w)
                    self.assertEqual(labels(a, b), (r['label'], r['label']))
                    m = by_id[r['mirror_id']]
                    self.assertEqual((m['left'], m['right'], m['label']), (b, a, 2-r['label']))
                    self.assertEqual(m['mirror_id'], r['id'])
                    if r['bucket'] == 'equal_leading_zero':
                        self.assertTrue(a == b and a.startswith('0'))
                    elif r['bucket'] == 'equal_significant':
                        self.assertTrue(a == b and not a.startswith('0'))
                    elif r['bucket'] == 'last_difference':
                        self.assertTrue(a[:-1] == b[:-1] and a[-1] != b[-1])
                    elif r['bucket'] == 'early_conflicting_tail':
                        self.assertNotEqual(a[0], b[0])
                        self.assertNotEqual(a[1:], b[1:])
                        self.assertNotEqual(a[0] < b[0], a[1:] < b[1:])
                    else:
                        self.assertNotEqual(a, b)
                        self.assertNotEqual(a[:-1], b[:-1])
                        self.assertFalse(
                            (a[0] < b[0] and a[1:] > b[1:])
                            or (a[0] > b[0] and a[1:] < b[1:])
                        )

    def test_complete_transition_independent_of_implementation(self):
        table = transition_table()
        self.assertEqual(len(table), 300)
        self.assertEqual(
            len({(r['state'], r['digitA'], r['digitB']) for r in table}), 300,
        )
        # Realizable representative prefixes encode each state, so comparison
        # of whole two-digit strings provides an independent exhaustive key.
        prefix = {LT: ('1', '2'), EQ: ('1', '1'), GT: ('2', '1')}
        for row in table:
            a, b = prefix[row['state']]
            expected, duplicate = labels(a + str(row['digitA']), b + str(row['digitB']))
            self.assertEqual(expected, duplicate)
            self.assertEqual(row['expected'], expected)
        for width in EVAL_WIDTHS:
            for row in holdout(width):
                state = EQ
                for a, b in zip(row['left'], row['right'], strict=True):
                    state = reference_transition(state, int(a), int(b))
                self.assertEqual(state, row['label'])

    def test_rejects_outside_declared_input_domain(self):
        for w in (0, 3, 5, True):
            with self.assertRaises(ValueError):
                holdout(w)
        for args in ((-1, 0, 0), (True, 0, 0), (1, -1, 9), (2, 4, 10)):
            with self.assertRaises(ValueError):
                reference_transition(*args)
        for args in (('', ''), ('01', '1'), ('-0', '00'), ('١', '1')):
            with self.assertRaises(ValueError):
                labels(*args)


if __name__ == '__main__':
    unittest.main()
