"""Structural fixtures for final annotation provenance (not corpus/model tests)."""
import unittest

from vm_authentic_final_step_v55 import verify_record


class FinalStepV55(unittest.TestCase):
    def check(self,question,trace):
        return verify_record({'question':question,'answer':trace},8)

    def test_malformed_record_refuses(self):
        self.assertEqual(verify_record({"question":"Not enough data"}),("malformed_source_record",None,False))

    def test_left_intermediate_and_visible_operand(self):
        why,r,exact=self.check('The stock has 4 and 7. A later delivery brings 3.',
                               '<<4+7=11>> then <<11+3=14>>\n#### 14')
        self.assertIsNone(why)
        self.assertTrue(exact)
        self.assertEqual((r['operator'],r['operand_pointer'],r['accumulator_side'],r['verified_intermediate']),('+',2,'left',11))

    def test_right_subtraction_and_nonadjacent_predecessor(self):
        why,r,exact=self.check('Two lots hold 4 and 7. The inventory count is 20.',
                               '<<4+7=11>> later <<20/4=5>> then <<20-11=9>>\n#### 9')
        self.assertIsNone(why)
        self.assertTrue(exact)
        self.assertEqual((r['operator'],r['operand_pointer'],r['accumulator_side'],r['predecessor_gap']),('-',2,'right',2))

    def test_visible_operand_also_prior_result_refused(self):
        why,r,exact=self.check('Counts are 4, 7, and 3.',
                               '<<4+7=11>> then <<7-4=3>> then <<11+3=14>>\n#### 14')
        self.assertEqual(why,'visible_operand_also_matches_preceding_result')
        self.assertIsNone(r)
        self.assertTrue(exact)

    def test_repeated_predecessor_refused(self):
        why,r,exact=self.check('Counts are 4, 7, and 3.',
                               '<<4+7=11>> then <<8+3=11>> then <<11+3=14>>\n#### 14')
        self.assertEqual(why,'no_unique_preceding_result_operand')
        self.assertIsNone(r)
        self.assertTrue(exact)

    def test_no_final_gold_and_invalid_prefix_refused_separately(self):
        a,_,exact_a=self.check('Counts are 4, 7, and 3.','<<4+7=11>> then <<11+3=14>>\n#### 15')
        b,_,exact_b=self.check('Counts are 4, 7, and 3.','<<4+7=12>> then <<12+3=15>>\n#### 15')
        self.assertEqual((a,exact_a),('last_marker_not_exact_final_gold',False))
        self.assertEqual((b,exact_b),('unverified_preceding_integer_calculation',True))

    def test_decimal_notation_and_duplicate_question_literal_refused(self):
        trace='<<4+7=11>> then <<11+3=14>>\n#### 14'
        self.assertEqual(self.check('Counts are 4, 7, and 3.5.',trace)[0],'ambiguous_raw_number_notation')
        self.assertEqual(self.check('Counts are 4, 7, 3 and 3.',trace)[0],'other_operand_not_unique_literal_or_orientation')


if __name__=='__main__':
    unittest.main()
