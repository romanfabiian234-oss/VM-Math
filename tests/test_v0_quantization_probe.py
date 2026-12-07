import unittest
import numpy as np
from v0_quantization_probe import quantize


class PackedStorage(unittest.TestCase):
    def test_int4_odd_tail_and_float_bias(self):
        raw={"w":np.array([[-7,0,7]],dtype=np.float32),
             "b":np.array([0,2,3],dtype=np.float32)}
        restored,size=quantize(raw,4,False)
        self.assertEqual(size,2+4+12)
        for k in raw:
            self.assertTrue(np.array_equal(raw[k],restored[k]))

    def test_int8_channel_with_empty_range(self):
        raw={"w":np.array([[0,-127,254],[0,0,-254]],dtype=np.float32)}
        restored,size=quantize(raw,8,True)
        self.assertEqual(size,6+3*4)
        self.assertTrue(np.array_equal(raw["w"],restored["w"]))
