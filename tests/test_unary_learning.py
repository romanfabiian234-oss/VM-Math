import unittest
from unary_learning import samples,generate
import random

class UnaryLearningTest(unittest.TestCase):
    def test_ast_unary_and_binary_labels(self):
        self.assertEqual(samples("-x--y+3"),[("-", "start",1),("-","atom",0),("-","sign",1),("+","atom",0)])
        self.assertEqual(samples("(-2)+(3)")[1],("+",")",0))

    def test_random_generator_is_valid(self):
        for i in range(12):samples(generate(random.Random(i),i,True))
