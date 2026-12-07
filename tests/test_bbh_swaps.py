import unittest
import numpy as np
from bbh_swaps import parse,exact,pointer
from binding_pointer import W

class SwapStateTest(unittest.TestCase):
    def test_atomic_swap_at_every_step(self):
        q="At the start of the game: Ana has a red ball, Beno has a blue ball, and Ciro has a yellow ball. First, Ana and Beno swap balls. Then, Ciro and Ana swap balls. At the end, Ana has the\nOptions:\n(A) red ball\n(B) blue ball\n(C) yellow ball"
        i,m,a,v=parse(q,3)
        w=np.zeros(W,np.float32);w[-4]=1
        self.assertEqual(exact(i,m)[a],pointer(i,m,a,w))
        self.assertEqual(pointer(i,m,a,w),"yellow")
        with self.assertRaises(ValueError):
            parse(q.replace("First, Ana and Beno swap balls.","First, an unknown action occurs."),3)
