import json
import unittest
from vm_math_exact import solve


class LedgerInterface(unittest.TestCase):
    def test_clarification_is_about_target_actor(self):
        js=dict(mode="ambiguous",context=("Mira started with 8 grams. Tova started with 9 grams. "
                 "One of Mira and Tova gave 3 grams to the other."),
                query="What is the final amount for Mira in grams?")
        a=solve("ledger-events",json.dumps(js))
        self.assertEqual(a["possible"],["5","11"])
        self.assertEqual(a["clarification"]["who_gave"],["mira","tova"])
        self.assertEqual(a["clarification"]["worst_remaining"],1)

    def test_explicit_mode_required(self):
        q=json.dumps(dict(context="Mira started with 5 grams.",query="What now?"))
        self.assertEqual(solve("ledger-events",q)["status"],"unsupported")
