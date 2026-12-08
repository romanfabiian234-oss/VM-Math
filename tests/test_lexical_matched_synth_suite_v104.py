"""Include the dependency-free matched lexical checks in the normal unittest suite."""
from unittest import TestCase
import torch
from test_neural_text_group_lexical_v102 import (
    test_control_realigns_only_features_and_preserves_padding,
    test_v99_parity_and_gradients_in_both_arms,
)
from test_neural_text_alias_twohop_v104 import (
    test_lexical_hops_follow_binding_not_direct_overlap,
    test_zero_gain_and_gradients_in_both_arms,
)


class MatchedLexicalSmoke(TestCase):
    def test_v102_physical_permutation(self):
        with torch.random.fork_rng(devices=[]):
            test_control_realigns_only_features_and_preserves_padding()

    def test_v102_start_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            test_v99_parity_and_gradients_in_both_arms()

    def test_v104_held_free_alias_feature(self):
        with torch.random.fork_rng(devices=[]):
            test_lexical_hops_follow_binding_not_direct_overlap()

    def test_v104_start_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            test_zero_gain_and_gradients_in_both_arms()
