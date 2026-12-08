from copy import deepcopy
import unittest

from audit_finqa_order_scope import candidate


class FinQAOrderScopeTest(unittest.TestCase):
    def test_unique_common_axis_and_original_program(self):
        r={"table":[["Name","2022"],["Alpha","$ 10.40"],["Beta","$ 8.10"]],
           "qa":{"program":"greater(10.4, 8.1)","exe_ans":"yes",
                 "question":"In 2022 did Alpha report more than Beta?",
                 "gold_inds":{"table_1":"","table_2":""}}}
        self.assertEqual(candidate(r),("machine_candidate",("GT","yes")))
        bad=deepcopy(r)
        bad["table"].append(["Gamma","$ 10.40"])
        self.assertEqual(candidate(bad),("not_unique_numeric_cells",None))
        bad=deepcopy(r)
        bad["qa"]["question"]="Did Alpha report more than Beta?"
        self.assertEqual(candidate(bad),("missing_explicit_name_or_axis",None))
