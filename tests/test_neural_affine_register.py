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
