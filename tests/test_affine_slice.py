import unittest
from fractions import Fraction as Q

from affine_slice import Write,evaluate
from affine_slice_probe import oracle,panel


class AffineSliceTest(unittest.TestCase):
    def test_independent_forward_reference(self):
        for mode in ('dead','overwrites','cancel','address','mixed'):
            for v,ops,q in panel(373192,mode,43):
                self.assertEqual(evaluate(v,ops,q).values,oracle(v,ops,q))

    def test_unknown_destination_not_assumed_dead(self):
        seq=((Write(0,(),19),Write(1,(),10)),)
        self.assertEqual(evaluate((1,2),seq,0).values,{Q(1),Q(19)})
        self.assertEqual(evaluate((1,2),seq,0,limit=1).status,'unresolved')

    def test_incorrect_or_unsupported_event_never_ignored(self):
        for seq in (((),),((Write(5,(),0),),),((Write(0,((0,0.5),),0),),)):
            with self.assertRaises(ValueError):
                evaluate((1,2),seq,0)
