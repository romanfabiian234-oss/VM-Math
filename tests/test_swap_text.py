import unittest

from swap_text import solve


class SwapTextTest(unittest.TestCase):
    def test_flags_and_unrelated_uncertainty(self):
        names = ('Ada','Bea','Cia','Dora')
        text = ('Unless flag spring is set, Ada and Bea exchange cards.',
                'Ada and Bea swap cards if flag spring is set.',
                'Cia and Dora may swap their cards.')
        self.assertEqual(solve(names,text,'Ada').candidates, {'Bea'})
        self.assertEqual(solve(names,text,'Dora').status, 'ambiguous')

    def test_unrecognized_claim_is_not_safe_to_ignore(self):
        names = ('Ada','Bea','Cia')
        for text in ('"Ada and Bea swap cards."','Ada and Bea swap cards. Cia takes one.',
                     'Ada and Bea do not disagree about swapping.', 'Ada and Cee may swap cards.'):
            self.assertEqual(solve(names, (text,), 'Cia').status, 'unsupported')

    def test_frontier_limit_reports_unresolved(self):
        result = solve(('Ada','Bea'),('If flag p is set, Ada and Bea swap cards.',
                                      'If flag p is set, Ada and Bea swap cards.'),'Ada',limit=1)
        self.assertEqual(result.status,'unresolved')
        self.assertEqual(result.candidates,{'Ada','Bea'})
