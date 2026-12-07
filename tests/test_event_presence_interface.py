import json
import unittest
from vm_math_exact import solve


class PresenceInterface(unittest.TestCase):
    def call(self,context,mode="presence"):
        return solve("ledger-events",json.dumps(dict(mode=mode,
          context="Mira started with 9 grams. Tova started with 8 grams. "+context,
          query="What is the final amount for Mira in grams?")))

    def test_unknown_then_gross_scope(self):
        x="It is not known whether Mira gave Tova 2.5 grams. It is not known whether Mira gave Tova 1.5 grams. "
        self.assertEqual(self.call(x)["possible"],["5","13/2","15/2","9"])
        got=self.call(x+"The total amount moved by unresolved occurrences was 2.5 grams.")
        self.assertEqual(got["possible"],["13/2"])

    def test_explicit_constraints_not_silently_ignored(self):
        x=("It is not known whether Mira gave Tova 2 grams. "
           "Exactly 1 of the unresolved occurrences happened. "
           "The total amount moved by unresolved occurrences was 2 grams.")
        self.assertEqual(self.call(x)["status"],"unsupported")
        self.assertEqual(self.call(x.replace("2 grams.", "2 dollars.") )["status"],"unsupported")

    def test_duplicate_explicit_identifier(self):
        x="Event r1 was confirmed: Mira gave Tova 2 grams."
        got=self.call(x+" "+x,"identity")
        self.assertEqual((got["possible"],got["repeated_reports"]),(["7"],1))
