import unittest

from audit_fixedpoint_consensus import plan_signature
from train_constant_planner import CORE


class FixedpointConsensusTests(unittest.TestCase):
    def test_order_only_commutes_for_add_and_multiply(self):
        stop=(4,0,0)
        a=[(2,0,1),(1,CORE,2),stop]
        b=[(2,1,0),(1,CORE,2),stop]
        c=[(2,1,0),(1,2,CORE),stop]
        self.assertEqual(plan_signature(a,3,0),plan_signature(b,3,0))
        self.assertNotEqual(plan_signature(a,3,0),plan_signature(c,3,0))

    def test_does_not_conflate_evidence_or_accept_unused_steps(self):
        stop=(4,0,0)
        self.assertNotEqual(plan_signature([(2,1,0),stop],3,0),plan_signature([(2,1,2),stop],3,0))
        self.assertIsNone(plan_signature([(2,0,1),(1,0,2),stop],3,0))
        self.assertIsNone(plan_signature([(2,0,19),stop],3,0))
        self.assertIsNone(plan_signature([(2,0,1)],3,0))


if __name__=="__main__":
    unittest.main()
