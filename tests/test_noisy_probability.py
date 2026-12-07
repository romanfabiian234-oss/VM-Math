import unittest
from fractions import Fraction as Q
from noisy_probability import additive_likelihood,combine_independent,inferred
from noisy_probability_probe import oracle,panel


class NoisyProbabilityTest(unittest.TestCase):
    def test_enumeration_with_noise_and_signed_inputs(self):
        for mode in ('perfect','parity','ordinary'):
            for events,n,errors,base in panel(639391,mode,52):
                m=inferred(events,additive_likelihood(n,errors),base=base)
                self.assertEqual((m.evidence,m.mean,m.variance),oracle(events,n,errors,base))

    def test_likelihood_not_a_distribution_over_the_states(self):
        x=inferred(((1,4,Q(1,2)),),{0:Q(1),1:Q(1)})
        self.assertEqual((x.evidence,x.mean),(Q(1),Q(2)))

    def test_impossible_and_unsupported_contracts(self):
        with self.assertRaises(ValueError):additive_likelihood(1,{0:Q(1,2)})
        self.assertEqual(inferred((),{1:Q(1)}).status,'impossible')
        self.assertEqual(combine_independent(({0:Q(1,2)},{0:Q(1,3),1:Q(1,4)})),{0:Q(1,6)})

    def test_prepared_table_refuses_an_uncomputed_total(self):
        from noisy_probability import posterior,prepare
        table=prepare(((1,2,Q(1,2)),),{0})
        self.assertEqual(posterior(table,{0:Q(1)}).mean,Q(0))
        with self.assertRaises(ValueError):
            posterior(table,{1:Q(1)})
