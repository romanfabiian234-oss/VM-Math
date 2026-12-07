import unittest
from scoped_operations import solve


class ScopedOperationTest(unittest.TestCase):
    def test_zero_division_not_used_to_guess_unknown_definition(self):
        start={'Ada':4}
        self.assertEqual(solve(start,('Apply foo to Ada with 0.',),'Ada').status,'unresolved')
        self.assertEqual(solve(start,('From now on, foo means divide.',
                                      'Apply foo to Ada with 0.'),'Ada').status,'contradiction')

    def test_future_definition_cannot_bind_past_read(self):
        start={'Ada':4}
        seq=('Apply foo to Ada with 3.','From now on, foo means set.')
        self.assertEqual(solve(start,seq,'Ada').status,'ambiguous')

    def test_slice_does_not_hide_failure_in_another_register(self):
        start={'Ada':4,'Belle':6}
        self.assertEqual(solve(start,('From now on, foo means divide.',
                                      'Apply foo to Belle with 0.'),'Ada',prune=True).status,'contradiction')
        self.assertEqual(solve(start,('Apply foo to Belle with 0.',),'Ada',prune=True).status,'unresolved')
