import unittest
from narrative_joint_ledger import execute,check_arithmetic


class Joint(unittest.TestCase):
    def test_sender_cannot_give_unowned_boxes(self):
        story="Mira started with 1 boxes. Tova started with 2 boxes. Mira gave Tova 4 boxes."
        q="What is the final amount for Tova in boxes?"
        r=execute(story,q)
        self.assertEqual(r.status,"inconsistent")
        self.assertTrue(check_arithmetic(r.trace,r,"tova",1))

    def test_transfer_conserves_total(self):
        story="Mira started with 5 boxes. Tova started with 2 boxes. Mira gave Tova 4 boxes."
        q="What is the final amount for Tova in boxes?"
        r=execute(story,q)
        self.assertEqual(r.amount,6)
        self.assertTrue(check_arithmetic(r.trace,r,"tova",1))
