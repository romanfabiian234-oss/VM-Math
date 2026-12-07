import unittest
from event_aggregate import infer
from event_presence import compile_case


class Aggregate(unittest.TestCase):
    def test_accumulated_weight_names_scope(self):
        t=("Mira started with 9 grams. Tova started with 10 grams. "
           "It is not known whether Mira gave Tova 4 grams. "
           "It is not known whether Mira gave Tova 7 grams.")
        e,who,sc,k=compile_case(t,"What is the final amount for Mira in grams?")
        self.assertEqual(infer(e,who,4).result.values,(5,))
        self.assertEqual(infer(e,who,4,weights={2:4}).result.values,(5,))
        self.assertEqual(infer(e,who,6).result.status,"inconsistent")

    def test_exact_scale_no_float_or_incompatible_unit(self):
        from fractions import Fraction as Q
        from event_aggregate import rational_weights
        self.assertEqual(rational_weights(Q(1,6),{3:Q(1,2),4:Q(1,3)}),(1,{3:3,4:2}))
        with self.assertRaises(OverflowError):
            rational_weights(Q(1,991),{4:Q(1,997)},max_den=4096)

    def test_unique_subset_does_not_assume_chronological_feasibility(self):
        from event_aggregate import adaptive_aggregate
        t=("Mira started with 2 grams. Tova started with 10 grams. "
           "It is not known whether Mira gave Tova 4 grams. "
           "It is not known whether Tova gave Mira 7 grams.")
        e,who,sc,k=compile_case(t,"What is the final amount for Mira in grams?")
        self.assertEqual(adaptive_aggregate(e,who,4)[1].status,"inconsistent")
        self.assertEqual(adaptive_aggregate(e,who,7)[1].values,(9,))

    def test_two_marginal_observations_share_one_event_world(self):
        from event_joint_aggregate import measure
        t=("Mira started with 11 grams. Tova started with 10 grams. "
           "It is not known whether Mira gave Tova 4 grams. "
           "It is not known whether Mira gave Tova 7 grams.")
        events,who,sc,k=compile_case(t,"What is the final amount for Mira in grams?")
        # Both totals are individually reachable but have no common assignment.
        m=measure(events,who,(4,7),{2:(4,4),3:(7,7)})
        self.assertEqual(m.result.status,"inconsistent")
