import unittest
import torch

from neural_first_calibration import CORE,FirstCalibration,decode,labels,partial_action_loss


class FirstCalibrationTests(unittest.TestCase):
    def test_masks_and_gradient(self):
        o=torch.tensor([[1.,1.,1.,1.,0.],[1.,1.,1.,1.,0.]])
        pair=torch.full((2,4,CORE**2),-1e4)
        pair[:,:,:3*CORE]=torch.linspace(-2.,1.,3*CORE)
        t=labels([([3],[0],[(0,(0,),(1,))]),([3],[0],[(1,(1,),(2,))])])
        self.assertEqual(t.sum(1).tolist(),[2,1])
        cal=FirstCalibration()
        out=cal(o,pair)
        self.assertTrue((out.reshape(2,4,-1)[:,:,3*CORE:]<=-1e7).all())
        loss=partial_action_loss(out,t)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(cal.log_pair_scale.grad))
        self.assertEqual(decode(torch.tensor([3*CORE**2+2*CORE+4])).tolist(),[[3,2,4]])
