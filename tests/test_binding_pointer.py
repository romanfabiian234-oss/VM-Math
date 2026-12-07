import unittest
import numpy as np
from binding_pointer import choose,W,cases

class BindingPointerTest(unittest.TestCase):
    def test_same_key_and_no_future(self):
        z=np.zeros(W,np.float32);z[-4]=1
        row=(["a","b","a","a"],[10,20,30,40],3,"a",2)
        self.assertEqual(choose(row,z,"mask"),2)
        self.assertIsNone(choose((row[0],row[1],3,"c",None),z,"mask"))

    def test_missing_fixture(self):
        for names,_,limit,q,target in cases(8181,40,(6,8),"abcdefgop",True):
            self.assertIsNone(target)
            self.assertNotIn(q,names[:limit])
