from fractions import Fraction as Q
import unittest,numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from assignment_circuit import Circuit,Unsupported
    from unary_learning import CODES
    from binding_pointer import W

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class AssignmentTest(unittest.TestCase):
    def test_shadowing_and_unary(self):
        p=np.zeros(W,np.float32);p[-4]=1
        q=np.zeros(8,np.float32)
        for k,i in CODES.items():q[i+2]=1 if k not in ("atom",")") else -1
        m=Circuit(np.array([4,4,0,0,2,0,0]),np.array([1,1,-1,0]),q,p)
        self.assertEqual(m.evaluate("Let a = 2; Let b = -a; Let a = 5; Evaluate a--b"),Q(3))
        with self.assertRaises(Unsupported):m.evaluate("Let a = b; Let b = 2; Evaluate a")
