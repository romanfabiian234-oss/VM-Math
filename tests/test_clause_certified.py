import unittest
from clause_certified import ANY,classify,solve_typed


class ClauseCertifiedTest(unittest.TestCase):
    def test_does_not_trust_words_in_quotes_or_hypotheses(self):
        for s in ('count is supposedly measured, not requested.',
                  '"count is measured, not requested."',
                  'count is measured, not observed.', 'count is measured, not requested. The memo is outdated.'):
            self.assertEqual(classify(s,'count'),ANY)

    def test_exact_polarity_and_identifier(self):
        self.assertEqual(classify('billing: not measured, but sought.','billing'),{'ask'})
        self.assertEqual(classify('billing: not measured, but sought.','tally'),ANY)

    def test_all_unrecognized_does_not_assert(self):
        p=solve_typed(((1,1,1,1),),(1,1,1,1),('count','weight','cost','space'),('?',)*4)
        self.assertEqual(p.status,'unresolved')
