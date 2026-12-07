import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from learned_arithmetic_chain import Net,make
from learned_digit_chain import DigitNet,digit_data
from learned_gsm_baseline import verified_arithmetic
from learned_register_chain import Address,read_story
from neural_checkpoint import read,same,write


class NeuralScaling(unittest.TestCase):
    def test_holdout_digits_length_and_word_axes(self):
        a,b,t,o,y,c=digit_data(np.random.default_rng(5),12,8,6,"word_blind")
        self.assertEqual(tuple(y.shape),(12,8,6))
        prev=torch.cat((a[:,None],y[:,:-1]),1)
        pw=10**torch.arange(6)
        sums=prev@pw
        rhs=b@pw
        calc=torch.where(o==0,sums+rhs,torch.where(o==1,sums-rhs,
                         torch.where(o==2,rhs-sums,sums*rhs)))%10**6
        self.assertTrue(torch.equal(calc,y@pw))
        z,rr,p=DigitNet(24,"pairs")(a,b,t)
        self.assertEqual(tuple(z.shape),(12,8,6,10))
        self.assertTrue(torch.isfinite(z).all())

    def test_architecture_and_known_tensors(self):
        a,x,y=make(np.random.default_rng(9),7,5,"word_order")
        z=Net(24,"bottleneck")(a,x)
        self.assertEqual(tuple(z.shape),(7,5,2,10))

    def test_portable_checkpoint_tensor_state(self):
        obj={"state": {1: torch.arange(9), 2: torch.tensor([.375])},
             "param_groups":[{"lr":.002,"betas":(.9,.999)}], "step":43}
        with TemporaryDirectory() as d:
            p=Path(d)/"cp.npz"
            write(p,obj)
            self.assertTrue(same(read(p),obj))
            with self.assertRaises(FileExistsError):
                write(p,obj)

    def test_verified_teacher_arithmetic_not_arbitrary_code(self):
        self.assertEqual(verified_arithmetic("<<6/(3+1)=1.5>> <<2+3=6>> <<2**8=256>>"),"6/(3+1) = 1.5 ; ")
        self.assertEqual(verified_arithmetic("<<call(1)=2>> <<2/0=3>>"),"")

    def test_role_router_contract(self):
        a,m,q,_,_,_,s,t,_,_=read_story(np.random.default_rng(55),8,5,7,4,"combined")
        self.assertTrue(torch.equal(a[torch.arange(8)[:,None],s],m))
        self.assertTrue(torch.equal(a[torch.arange(8),t],q))
        self.assertEqual(tuple(Address("factor")(a,m).shape),(8,7,5))

    def test_action_supervision_multiple_pointers(self):
        from neural_trace_corpus import annotation
        from learned_trace_planner import Planner, batch, loss
        spans,trace=annotation("Ada had 4, spent 2 and got 4 more.","<<4-2=2>><<2+4=6>> #### 6")
        self.assertEqual((len(spans),len(trace)),(3,2))
        self.assertEqual(trace[0].left_slots,(0,2))
        self.assertEqual(trace[1].left_slots,(1,3))
        rows=[([2,7,8,9],(1,2,3),[(1,(0,2),(1,)),(0,(1,18),(0,2))])]
        x,idx,valid,o,l,r=batch(rows,[0])
        z=Planner(20,d=24)(x,idx,valid,3)
        self.assertTrue(torch.isfinite(loss(*z,o,l,r)))
