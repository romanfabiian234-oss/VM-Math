import unittest

from slice_bits import as_set,backward,compile_program,forward
from slice_bits_probe import small
from learned_slice import reference


class SliceBitsTest(unittest.TestCase):
    def test_exact_formulas(self):
        for n,s,q in small(765170):
            encoded=compile_program(n,s)
            self.assertEqual(as_set(backward(encoded,n,q)),reference(n,s,q))
            self.assertEqual(backward(encoded,n,q),forward(encoded,n)[q])

    def test_same_register_read_and_write(self):
        encoded=compile_program(3,((0,(0,1)),(1,()),(2,(0,))))
        self.assertEqual(as_set(backward(encoded,3,2)),{0,1})
