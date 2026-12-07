import unittest
from transfer_factor import make,train,features


class FactoredRoles(unittest.TestCase):
    def test_positions_separate_a_reversed_pair_when_given(self):
        e=make(4,"source",training=True)
        self.assertNotEqual(features(e.text,(e.sender,e.recipient),e.sender,"factor"),
                            features(e.text,(e.sender,e.recipient),e.recipient,"factor"))

    def test_independent_seed_reproducible(self):
        s=[make(i,"source",training=True) for i in range(15)]
        self.assertEqual(train(s,11,"factor"),train(s,11,"factor"))
