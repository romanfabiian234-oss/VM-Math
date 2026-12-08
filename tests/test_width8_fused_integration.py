import copy
from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_gauss_width_shadow import gauss_shadow_receipt
from pivot_risk_experiment import unit_first
from width8_fused_certificate import verify
from width8_fused_data import mechanism


CK = Path(__file__).resolve().parents[1] / "checkpoints"


class TestFusedIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.b,cls.ar,*_ = load_stack(CK,37)
        cls.source = packed(next(iter(mechanism()))[2],24)
        cls.baseline = cls.solve(None)
        cls.fused = cls.solve(40)

    @classmethod
    def solve(cls, scratch):
        return gauss_shadow_receipt(*cls.source, cls.b, cls.ar, unit_first,
                                    cap=30, max_size=8, scratch_cap=scratch)

    def test_new_route_is_explicit_and_storage_bound_unchanged(self):
        self.assertEqual(self.baseline["status"],"overflow")
        self.assertNotIn("scratch_events",self.baseline)
        self.assertEqual(verify(self.source,self.baseline)["certificate"],"bounded_refusal")
        self.assertEqual(self.fused["status"],"unique")
        self.assertLessEqual(self.fused["width"],30)
        self.assertEqual(verify(self.source,self.fused,scratch_cap=40)["certificate"],"exact_replay")
        self.assertFalse(verify(self.source,self.fused)["ok"])
        self.assertFalse(verify(self.source,self.fused,scratch_cap=48)["ok"])
        with self.assertRaises(ValueError):self.solve(29)

    def test_stored_output_and_receipt_cannot_be_forged(self):
        q=copy.deepcopy(self.fused)
        q["scratch_events"][0]["value"][1][0,-1] ^= 1
        self.assertFalse(verify(self.source,q,scratch_cap=40)["ok"])
        q=copy.deepcopy(self.fused)
        q["scratch_costs"]["multiply"] += 1
        self.assertFalse(verify(self.source,q,scratch_cap=40)["ok"])
        q=copy.deepcopy(self.fused)
        q["records"][-1][-1][1][0,0,-1] ^= 1
        self.assertFalse(verify(self.source,q,scratch_cap=40)["ok"])

    def test_too_narrow_scratch_does_not_commit_partial_row(self):
        q=self.solve(30)
        self.assertEqual(q["failure"],self.baseline["failure"])
        self.assertIsNone(q["final"])
        self.assertEqual(len(q["records"]),len(self.baseline["records"]))
        self.assertEqual(verify(self.source,q,scratch_cap=30)["certificate"],"bounded_refusal")
