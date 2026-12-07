import unittest
from fractions import Fraction as Q
from swap_flag_prob import Flag
from swap_repeat_shared import shared_repeats


class RepeatedPersistentFlagsTest(unittest.TestCase):
    def test_persistent_flag_never_reinterpreted(self):
        e=((0,1,Flag('a')),)
        self.assertEqual(shared_repeats(3,e,0,800,{'a':Q(1,3)}).masses,{(0,):Q(1)})
        self.assertEqual(shared_repeats(3,e,0,801,{'a':Q(1,3)}).masses,{(0,):Q(2,3),(1,):Q(1,3)})

    def test_excessive_world_count_remains_unresolved(self):
        e=((0,1,Flag('a')),(0,1,Flag('b')))
        self.assertEqual(shared_repeats(3,e,0,10,{'a':Q(1,2),'b':Q(1,2)},model_cap=3).status,'unresolved')
