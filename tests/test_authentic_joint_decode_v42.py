import unittest


class AuthenticJointDecodeTests(unittest.TestCase):
    def test_pair_correction_isolated_and_neutral_matches(self):
        import torch
        from vm_authentic_joint_decode_v42 import decode

        logits=dict(initial=torch.tensor([[3.,2.,-1.]]),operand1=torch.tensor([[1.,3.,-2.]]),
                    operand2=torch.tensor([[-2.,-1.,4.]]),depth_logits=torch.tensor([[2.,0.]]),
                    op1=torch.tensor([[.5,.2,.1]]),op2=torch.tensor([[.2,1.,0.]]),
                    predicted_depth=2,runtime_steps=2)
        pair=torch.zeros(1,3,3,3)
        pair[0,0,1,1]=30.
        pair[0,torch.arange(3),torch.arange(3)]=-1e9
        logits['operand_pair_operator_logits']=pair
        g=decode(logits,3,mode='greedy')
        j=decode(logits,3,mode='joint')
        n=decode(logits,3,mode='pair',neutral_pair=True)
        a=decode(logits,3,mode='pair')
        self.assertEqual(g['plan'],j['plan'])
        self.assertEqual(j['candidates'],n['candidates'])
        self.assertEqual(a['combinations_scored'],6)
        self.assertTrue(all(len(set(x['plan'][::2]))==3 for x in a['candidates']))
        self.assertTrue(any(x['plan'][1]!=j['plan'][1] for x in a['candidates']))
        bad=dict(logits,depth_logits=torch.tensor([[0.,1.]]),predicted_depth=3,runtime_steps=3)
        self.assertIsNone(decode(bad,3,mode='pair')['plan'])
