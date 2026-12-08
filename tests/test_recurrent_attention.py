import unittest
import torch

from learned_recurrent_attention import AttentiveFactor


class RecurrentAttentionTests(unittest.TestCase):
    def test_shared_weights_padding_and_effective_depth(self):
        torch.manual_seed(31)
        model=AttentiveFactor(20,True,1).eval()
        torch.manual_seed(31)
        deep=AttentiveFactor(20,True,3).eval()
        self.assertEqual(model.state_dict().keys(),deep.state_dict().keys())
        for name,x in model.state_dict().items():
            self.assertTrue(torch.equal(x,deep.state_dict()[name]))
        tok=torch.tensor([[2,6,7,9],[2,4,9,3]])
        pos=torch.tensor([[1,2],[1,2]])
        valid=pos>0
        mixed=torch.nn.functional.pad(tok[:1],(0,2))
        with torch.no_grad():
            full=model(tok,pos,valid,3)
            padded=model(mixed,pos[:1],valid[:1],3)
            refined=deep(tok,pos,valid,3)
        for a,b in zip(full,padded,strict=True):
            self.assertTrue(torch.allclose(a[:1],b,atol=2e-6,rtol=2e-5))
        self.assertFalse(torch.allclose(full[0],refined[0]))


if __name__=="__main__":
    unittest.main()
