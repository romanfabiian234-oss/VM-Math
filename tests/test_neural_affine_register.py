import unittest
from unittest.mock import patch

import numpy as np
import torch

from audit_affine_register_transfer import seal
from train_neural_affine_register import P,Register,allowed,sample,sequence_labels


class NeuralAffineRegisterTests(unittest.TestCase):
    def test_reference_wrap_and_inverse(self):
        self.assertEqual(sequence_labels(16,[(0,1),(1,1),(2,2),(3,2)])[0],(0,16,15,16))
        with self.assertRaises(ValueError):
            sequence_labels(3,[(3,0)])

    def test_held_partition_excludes_instruction_sequence_across_starts(self):
        fit,inputs=sample(4,64,np.random.default_rng(8),"fit")
        held,other=sample(4,64,np.random.default_rng(8),"eval")
        self.assertFalse(set(z for _,z in inputs)&set(z for _,z in other))
        self.assertTrue(all(allowed(z,"fit") and not allowed(z,"eval") for _,z in inputs))
        self.assertEqual(fit[-1].shape,held[-1].shape)

    def test_causal_and_no_reference_runtime(self):
        torch.manual_seed(5)
        v=Register(width=8).eval()
        x=torch.tensor([2,4])
        op=torch.tensor([[0,1,2,3],[3,2,1,0]])
        k=torch.tensor([[1,2,3,4],[5,6,7,8]])
        alt=k.clone()
        alt[:,3]+=1
        with patch("train_neural_affine_register.sequence_labels",side_effect=AssertionError("not inferable")):
            for arm in ("soft","hard"):
                a=v(x,op,k,arm);b=v(x,op,alt,arm)
                self.assertEqual(a.shape,(2,4,P))
                self.assertTrue(torch.equal(a[:,:3],b[:,:3]))

    def test_equivalent_sequences_are_different_and_neutral_free(self):
        (x,o,k),y,_=seal(8,7)
        self.assertTrue(torch.equal(x[::2],x[1::2]))
        self.assertTrue(torch.equal(y[::2,-1],y[1::2,-1]))
        self.assertTrue(((o[::2]!=o[1::2])|(k[::2]!=k[1::2])).any(1).all())
        self.assertTrue((k[o<2]>0).all())
        self.assertTrue((k[o>=2]>1).all())

    def test_scaled_and_ring_parameterization(self):
        model=Register(width=16,modulus=31,ring="ordered")
        ctrl=Register(width=16,modulus=31,ring="scrambled")
        dual=Register(width=16,modulus=31,ring="dual")
        foil=Register(width=16,modulus=31,ring="dual-scrambled")
        self.assertTrue(torch.equal(model.circular_code[:,:8],dual.circular_code[:,:8]))
        self.assertTrue(torch.equal(dual.circular_code[:,:8],foil.circular_code[:,:8]))
        self.assertTrue(torch.equal(dual.circular_code[0,8:],foil.circular_code[0,8:]))
        for k in range(8):
            self.assertTrue(torch.equal(model.circular_code[:,k].sort().values,ctrl.circular_code[:,k].sort().values))
            self.assertTrue(torch.equal(dual.circular_code[:,k+8].sort().values,foil.circular_code[:,k+8].sort().values))
        self.assertEqual(sum(x.numel() for x in dual.parameters()),sum(x.numel() for x in foil.parameters()))
        self.assertEqual(sequence_labels(30,((0,1),(3,2),(1,2)),31)[0],(0,0,29))

    def test_stepwise_ring_is_matched_and_uses_only_current_operation(self):
        routed=Register(width=16,modulus=31,ring="dual-routed").eval()
        shared=Register(width=16,modulus=31,ring="dual-shared").eval()
        shared.load_state_dict(routed.state_dict())
        self.assertTrue(torch.equal(routed.circular_code,shared.circular_code))
        self.assertTrue(torch.allclose(routed.step_ring_mask.square().sum(1),shared.step_ring_mask.square().sum(1)))
        start=torch.tensor([1])
        a=torch.tensor([[0,3,0,2]])
        k=torch.tensor([[5,9,6,1]])
        b=a.clone();b[:,2]=3
        for v in (routed,shared):
            self.assertTrue(torch.equal(v(start,a,k,"hard")[:,:2],v(start,b,k,"hard")[:,:2]))

    def test_teacher_view_is_for_training_only_and_aligned(self):
        from train_neural_affine_register import teacher_logits
        v=Register(width=8)
        x=torch.tensor([2,4])
        o=torch.tensor([[0,1],[2,3]])
        k=torch.tensor([[3,6],[5,3]])
        y=torch.tensor([[5,16],[3,1]])
        teacher=teacher_logits(v,x,o,k,y,"hard")
        self.assertTrue(torch.allclose(teacher[:,0],v(x,o[:,:1],k[:,:1],"hard")[:,0]))
        self.assertTrue(torch.allclose(teacher[:,1],v(y[:,0],o[:,1:],k[:,1:],"hard")[:,0]))
        v.eval()
        with self.assertRaises(ValueError):
            teacher_logits(v,x,o,k,y,"hard")
