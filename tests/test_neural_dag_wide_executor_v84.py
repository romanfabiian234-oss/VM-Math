"""Pinned frozen DigitNet smoke, independent original plans; not a 512 proof."""
import unittest
from pathlib import Path

import torch

from audit_grounded_dag_v79 import NEURAL,plan
from audit_neural_plan_execution import calc
from vm_neural_grounded_pipeline import load_executor

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"checkpoints"/"neural-digit37-pairs.npz"
SEAL="4d018d7639cae1b816f6f8aea5864d917469443b85cd887727d12668cad6734b"


def node(op,l,r):
    return dict(op=op,left=l,right=r)


@torch.inference_mode()
def run_smoke(net,p,values,cap):
    """Test-only envelope; runtime has no reference result or repair."""
    verified=plan(p,len(values))
    trace=[]
    if verified is None:return "invalid",trace
    for op,*refs in verified:
        x,y=(values[i] if kind=="raw" else trace[i] for kind,i in refs)
        if not (0<=x<=cap and 0<=y<=cap):
            return "scope_input",trace
        z=calc(net,NEURAL[op],x,y,wide=True)
        if z is None or z.denominator!=1:
            return "neural_refusal",trace
        if not 0<=z<=cap:
            return "scope_output",trace
        trace.append(int(z))
    return "ok",trace


class NarrowSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=load_executor(PATH,expected_sha256=SEAL)

    def test_explicit_three_digit_wide_product_and_repeated_slot(self):
        a=[node("+",("raw",0),("raw",1)),node("-",("step",0),("raw",2))]
        b=[node("*",("raw",0),("raw",1)),node("-",("step",0),("raw",2))]
        c=[node("+",("raw",0),("raw",1)),node("+",("step",0),("step",0))]
        d=[node("+",("raw",0),("raw",1)),node("-",("step",0),("raw",2))]
        self.assertEqual(run_smoke(self.net,a,[245,211,216],512),("ok",[456,240]))
        self.assertEqual(run_smoke(self.net,b,[34,14,125],512),("ok",[476,351]))
        self.assertEqual(run_smoke(self.net,c,[173,82],512),("ok",[255,510]))
        self.assertEqual(run_smoke(self.net,d,[511,1,183],512),("ok",[512,329]))

    def test_learned_refusal_scope_and_future_ref(self):
        a=[node("+",("raw",0),("raw",1)),node("-",("step",0),("raw",2))]
        b=[node("-",("raw",0),("raw",1)),node("+",("step",0),("raw",2))]
        c=[node("+",("step",0),("raw",1)),node("-",("step",0),("raw",2))]
        self.assertEqual(run_smoke(self.net,a,[511,3,183],512),("scope_output",[]))
        self.assertEqual(run_smoke(self.net,a,[511,1,183],511),("scope_output",[]))
        self.assertEqual(run_smoke(self.net,b,[100,200,5],512),("neural_refusal",[]))
        self.assertEqual(run_smoke(self.net,c,[100,200,5],512),("invalid",[]))
