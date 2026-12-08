import unittest
import torch

from audit_joint_operands import score


class JointAudit(unittest.TestCase):
    def test_commutation_does_not_change_subtract_or_stop(self):
        target=torch.tensor([[0,4,-100],[1,4,-100],[2,4,-100]])
        a=torch.tensor([[0,4,0],[1,4,0],[4,2,0]])
        l=torch.tensor([[[True,False]]*3]*3)
        r=~l
        b=torch.ones_like(a)
        c=torch.zeros_like(a)
        x=score(a,b,c,target,l,r)
        self.assertEqual(x["whole_ordered"],0)
        self.assertEqual(x["whole_equivalent"],1)
        self.assertEqual(x["stops_early"],1)
        self.assertEqual(x["stop_at_correct_position"],2)
        self.assertEqual(x["correct_operation"],2)


if __name__=="__main__":
    unittest.main()
