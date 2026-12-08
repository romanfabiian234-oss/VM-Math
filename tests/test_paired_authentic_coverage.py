import unittest

from probe_paired_authentic_coverage import analyze


def row(body,steps="<<3*4=12>> <<12+2=14>> #### 14"):
    return {"question":body+" Lisa paid a fee of $2. How much did Lisa pay?","answer":steps}


class CoverageTests(unittest.TestCase):
    def test_only_source_candidates_no_labelling(self):
        data=analyze([row("Lisa bought 3 notebooks at $4 each."),row("Mara has 3 boxes of pencils. Each box has 4.")])
        self.assertEqual(data["unique_verified_sources"],2)
        self.assertEqual(data["candidate_families"],{"price":1,"grouped_count":1})
        self.assertFalse(data["ready_to_train"])

    def test_guard_rejects_qualifying_and_unresolved_clauses(self):
        data=analyze([row("If Lisa bought 3 notebooks at $4 each."),
                      row("They bought 3 notebooks at $4 each."),
                      row("Mara has 3 boxes of pencils. Each bag has 4."),
                      row("Lisa bought 3 notebooks at $4 each.","<<3*4=11>> <<11+2=13>> #### 13"),
                      row("Lisa bought 3 notebooks at $4 each.","<<3*4=12>> <<6+6=12>> #### 12")])
        self.assertEqual(data["unique_verified_sources"],0)
        self.assertEqual(data["rejects"],{"possible_qualifier":1,"non_name_actor":1,"different_container":1,
                         "no_matching_first_trace_multiplication":1,"not_an_independent_target":1})

    def test_final_question_is_required(self):
        data=analyze([{"question":"How many books does Ada have?","answer":"<<3*4=12>> <<12+5=17>> #### 17"}])
        self.assertEqual(data["with_separate_final_question_and_2_to_5_steps"],0)


if __name__=="__main__":
    unittest.main()
