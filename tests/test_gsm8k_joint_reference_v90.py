from unittest import TestCase

from audit_gsm8k_joint_reference_v90 import pair_correctness,pair_key,predict


class JointReferenceAuditTests(TestCase):
    def test_orientation_and_identical_pairs(self):
        a,b=('raw',0),('step',0)
        self.assertEqual(pair_correctness((b,a),(a,b),'+'),2)
        self.assertEqual(pair_correctness((b,a),(a,b),'-'),0)
        self.assertEqual(pair_correctness((b,a),(a,a),'*'),1)
        self.assertEqual(pair_key((b,a),'-'),(b,a))

    def test_joint_and_margins_can_disagree(self):
        a,b,c=[('raw',i) for i in range(3)]
        refs=[(a,b)]*4+[(b,a)]*3+[(c,a)]*2
        self.assertEqual(predict(refs,[a,b,c],'-',True),(a,b))
        self.assertEqual(predict(refs,[a,b,c],'-',False),(a,a))
        self.assertEqual(predict(refs,[a,b,c],'+',True),(a,b))
