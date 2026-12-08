"""Unit contracts for optional verified integer-only control rollout."""
from types import SimpleNamespace
import unittest

import numpy as np

from neural_adaptive_control_runtime import LearnedIntegerDispatch,rollout


def backend():
    cmp=np.array([[[0,0],[0,0]],[[1,0],[2,1]],[[2,2],[2,2]]],dtype=np.uint8)
    sub=np.zeros((2,2,2),dtype=np.uint8);add=sub.copy();rt=sub.copy()
    for a,b,c in np.ndindex(sub.shape):
        d=a-b-c
        sub[a,b,c]=(d&1)|((d<0)<<1);add[a,b,c]=a+b+c;rt[a,b,c]=a^b^c
    return (SimpleNamespace(cmp=cmp,sub=sub),None,add,None),rt


def program(a,b,op="add"):
    return dict(width=6,registers=[a,b,0,0,0,0],entry=45,program=[
        dict(address=45,op=op,left=0,right=1,dst=3,next=90),
        dict(address=90,op="halt")])


def unpack(reg):
    s,n,_=reg
    m=int("".join(str(x) for x in n.tolist()),2)
    return -m if s else m


class AdaptiveIntegerDispatchTest(unittest.TestCase):
    def test_integer_dispatch_handles_all_sign_combinations(self):
        b,r=backend()
        for op in ("add","sub"):
            for a in (-13,-1,0,3,11):
                for y in (-15,-2,0,4,7):
                    arow=program(a,y,op)
                    z=rollout(arow,b,r,None,lambda *_:False,integer_only=True)
                    self.assertEqual(z["status"],"halted",z)
                    self.assertEqual(unpack(z["registers"][3]),a+y if op=="add" else a-y)
                    self.assertEqual(z["learned_alu_dispatches"],1)

    def test_width_overflow_does_not_expose_partial_regs(self):
        b,r=backend()
        z=rollout(program(31,1),b,r,None,lambda *_:False,integer_only=True)
        self.assertEqual((z["status"],z["registers"]),("refused",None))

    def test_corrupted_cell_or_route_cannot_be_used(self):
        b,r=backend()
        r[0,0,0]=1
        with self.assertRaises(ValueError):LearnedIntegerDispatch(b,r)
        b,r=backend()
        b[2][1,1,1]=2
        with self.assertRaises(ValueError):LearnedIntegerDispatch(b,r)
