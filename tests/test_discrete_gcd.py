import json
from pathlib import Path
import unittest
from unittest.mock import patch

from discrete_gcd_runtime import Tables,execute
from experimental_gcd import demo
from portable_optimizer import public_model
from train_discrete_gcd import Cells,encode,decode

ROOT=Path(__file__).resolve().parents[1]
W=ROOT/"checkpoints"/"neural-gcd-discrete-v1-37-step600.npz"


class DiscreteGcdTest(unittest.TestCase):
    def test_demo_never_reads_the_reference_functions(self):
        with patch("train_discrete_gcd.reference",side_effect=RuntimeError("offline only")), \
             patch("train_discrete_gcd.gcd",side_effect=RuntimeError("offline only")):
            v=demo(W,"110000","110010")
        self.assertEqual(v["status"],"ok")
        self.assertEqual(v["result_bits"],"10")
        self.assertGreater(v["steps"],1)

    def test_fault_in_learned_subtraction_changes_live_result(self):
        model=Cells().eval();model.load_state_dict(public_model(W)[0])
        t=model.compiled()
        l,r=encode([(15,7),(48,50),(35,13),(63,17)],6)
        normal,status,_=execute(l,r,t)
        self.assertTrue((status==1).all())
        bad=t.sub.copy()
        bad[1,1,0]=2  # Force a borrow where the frozen neural cell predicted zero.
        earlier,bad_status,_=execute(l,r,Tables(t.cmp,t.seen,t.dispatch,bad))
        self.assertTrue((bad_status!=status).any() or decode(earlier)!=decode(normal))

    def test_the_audit_is_sealed_and_uses_two_real_checkpoints(self):
        a=json.loads((ROOT/"reports/neural-gcd-discrete-evidence.json").read_text())
        b=json.loads((ROOT/"reports/neural-gcd-discrete-seal.json").read_text())
        self.assertEqual(len(a),2)
        for v in a.values():
            self.assertEqual(sum(x["correct"] for x in v["local"]),72)
            self.assertEqual({k:{key:r[key] for key in b[k]} for k,r in v["results"].items()},b)

    def test_packed_int4_matches_all_frozen_fp32_decisions(self):
        from audit_gcd_compact import load
        m=Cells().eval();m.load_state_dict(public_model(W)[0])
        f=m.compiled()
        q,info=load(ROOT/"checkpoints"/"neural-gcd-discrete-v1-37-int4.npz")
        self.assertEqual(info["bits"],4)
        t=q.compiled()
        for key in ("cmp","seen","sub","dispatch"):
            self.assertTrue((getattr(f,key)==getattr(t,key)).all())
