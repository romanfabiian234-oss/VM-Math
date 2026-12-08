import unittest
from train_repair_curriculum import mix_ids


class RepairCurriculumTests(unittest.TestCase):
    def test_batch_indices_repeat_and_only_one_quarter_is_targeted(self):
        expected=mix_ids(900,45,32,83,37)
        self.assertEqual(expected,mix_ids(900,45,32,83,37))
        self.assertNotEqual(expected,mix_ids(900,45,32,37,37))
        usual,special=expected
        self.assertEqual((len(usual),len(special)),(24,8))
        self.assertTrue(all(0<=i<900 for i in usual))
        self.assertTrue(all(0<=i<45 for i in special))
