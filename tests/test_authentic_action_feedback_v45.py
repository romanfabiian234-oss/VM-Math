import unittest

from audit_authentic_action_feedback_v45 import first_key


class ActionFeedbackProtocolTests(unittest.TestCase):
    def test_semantic_prefix_and_interpretation(self):
        self.assertEqual(first_key([2,'+',0,'-',1]),first_key([0,'+',2,'+',1]))
        self.assertEqual(first_key([2,'*',0,'-',1]),first_key([0,'*',2,'+',1]))
        self.assertNotEqual(first_key([2,'-',0,'-',1]),first_key([0,'-',2,'-',1]))
        self.assertIsNone(first_key(None))
