import json
from pathlib import Path
import unittest
from unittest.mock import patch


from discrete_fraction_runtime import reduce
from experimental_fraction import show_model_result
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells,encode

ROOT=Path(__file__).resolve().parents[1]
CP=ROOT/"checkpoints"/"neural-gcd-discrete-v1-37-step600.npz"
GATE=ROOT/"checkpoints"/"neural-division-fraction-v1-37-step350.npz"


class FractionBitsTest(unittest.TestCase):
    def test_real_frozen_weights_and_oracle_absence(self):
        with patch("train_discrete_fraction.Fraction",side_effect=AssertionError("offline only")), \
             patch("train_discrete_gcd.gcd",side_effect=AssertionError("offline only")):
            v=show_model_result(CP,GATE,"110000","110010")
            self.assertEqual((v["status"],v["numerator_bits"],v["denominator_bits"]),("ok","11000","11001"))
            self.assertEqual(show_model_result(CP,GATE,"110000","0")["status"],"zero_denominator")
            z=show_model_result(CP,GATE,"00","100")
            self.assertEqual((z["numerator_bits"],z["denominator_bits"]),("0","1"))

    def test_bad_gate_is_not_repaired_with_exact_division(self):
        m=Cells().eval();m.load_state_dict(public_model(CP)[0])
        g=Gate().eval();g.load_state_dict(public_model(GATE)[0])
        table=g.compiled().copy()
        table[:,1]=0
        a,b=encode([(48,50)],6)
        _,_,s,_=reduce(a,b,m.compiled(),table)
        self.assertEqual(s.tolist(),[-2])

    def test_sealed_zero_denominators_and_valid_cases(self):
        r=json.loads((ROOT/"reports/neural-discrete-fraction-evidence.json").read_text())
        s=json.loads((ROOT/"reports/neural-discrete-fraction-seal.json").read_text())
        self.assertEqual(len(r),2)
        for fit in r.values():
            self.assertEqual(fit["correct_local"],6)
            for k,d in fit["results"].items():
                self.assertEqual({j:d[j] for j in s[k]},s[k])
                self.assertEqual(d["n"],d["valid"]+d["invalid_zero"])
                self.assertEqual(d["n"],d["division_trace_all"])
