import unittest
import numpy as np

from learned_statement_bind import tokenize,emit,WEIGHT,SUM,REFUSAL
from train_statement_bind import vocab


class StatementBindTest(unittest.TestCase):
    def test_masks_quantities_but_uses_neural_roles(self):
        v=vocab();q=("coins","stamps")
        a,n,i=tokenize("coins cost 2 each and stamps cost 7 each for a total of 73",q,v)
        b,r,j=tokenize("coins cost 8 each and stamps cost 9 each for a total of 63",q,v)
        np.testing.assert_array_equal(a,b);self.assertEqual(i,j)
        tag=[0]*len(a)
        for k,u in zip(i,(0,1,2)):tag[k]=u
        self.assertEqual(emit(WEIGHT,tag,i,n),(2,7,73))
        self.assertIsNone(emit(REFUSAL,tag,j,r))
