import unittest

from audit_aggregate_width import Deny,key


class AggregateAuditTests(unittest.TestCase):
    def test_number_and_punctuation_variants_share_fingerprint(self):
        self.assertEqual(key("Sue took 51.00 coins. Then she lost 2!"),
                         key("sue took 55 coins then she lost 3"))
        self.assertNotEqual(key("Sue took 51 coins"),key("Sue lost 51 coins"))

    def test_near_copy_and_unrelated_text(self):
        source="a b c d e f g h i j k l m n o p q r s t u v w x y z"
        x=Deny([source])
        self.assertEqual(x.reason(key(source)),"exact_fingerprint")
        self.assertEqual(x.reason(key(source[:-1]+"berry")),"near_four_gram")
        self.assertIsNone(x.reason(key("another story completely about apples and boxes")))
