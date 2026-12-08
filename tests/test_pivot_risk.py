"""Independent pivot policy, trust boundary, and learning-input tests."""
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_data import cases,expected_status
from pivot_risk_experiment import unit_first,admitted
from pivot_risk_model import FEATURE_DIM,PivotRisk,candidate_features,select_height,select_ranked


class TestPivotRisk(unittest.TestCase):
    def test_complete_holdout_pairs_and_width_controls(self):
        train=cases("train")
        held=cases("held")
        self.assertEqual((len(train),len(held)),(48,48))
        canon=lambda a:tuple(sorted(a))
        self.assertFalse({canon(z) for _,_,z in train}&{canon(z) for _,_,z in held})
        for (k,f,a),(k2,f2,b) in zip(held[::2],held[1::2]):
            self.assertEqual(k+"/perm",k2)
            self.assertEqual(f,f2)
            self.assertNotEqual(a,b)
            self.assertEqual(canon(a),canon(b))
            self.assertEqual(admitted(a,24),expected_status(f)!="refuse_input")

    def test_candidate_features_and_scores_never_use_disallowed_rows(self):
        rows=tuple(tuple(map(Q,r)) for r in ((1,2,3),(8,1,4)))
        s,n,d=packed(rows)
        e=np.array([False,True]);u=np.array([False,False])
        ids,x=candidate_features(e,u,0,s,n,d)
        np.testing.assert_array_equal(ids,[1]);self.assertEqual(tuple(x.shape),(1,FEATURE_DIM))
        m=PivotRisk();p=m(torch.from_numpy(x));self.assertTrue(torch.isfinite(p).all())
        self.assertEqual(select_ranked(ids,p.detach().numpy()),1)
        self.assertEqual(select_height(e,u,0,s,n,d),1)
        self.assertEqual(select_ranked([3,1],[.2,.2]),1)

    def test_frozen_backend_replay_and_immutable_frontier(self):
        rows=tuple(tuple(map(Q,r)) for r in ((2,1,5),(1,1,3)))
        args=packed(rows)
        cp=Path(__file__).resolve().parents[1]/"checkpoints"
        _,b,ar,*_=load_stack(cp,37)
        snapshots=[]
        def state_select(e,u,c,s,n,d):
            for A in (e,u,s,n,d):
                self.assertFalse(A.flags.writeable)
                with self.assertRaises(ValueError):A.setflags(write=True)
            snapshots.append(c);return unit_first(e,u)
        a=gauss(*args,b,ar,unit_first,state_select=state_select)
        b0=gauss(*args,b,ar,unit_first,pivot_prefix=(0,))
        self.assertEqual(snapshots,[0,1])
        self.assertNotEqual(a["pivots"],b0["pivots"])
        for x,y in zip(a["final"],b0["final"]):np.testing.assert_array_equal(x,y)
        for z in (a,b0):self.assertEqual(verify(args,z)["certificate"],"exact_replay")
        b0["rank"]=1
        self.assertFalse(verify(args,b0)["ok"])

    def test_training_only_screen_can_detect_pivot_sensitive_width(self):
        from pivot_risk_active_screen import preview
        rows=tuple(tuple(map(Q,r)) for r in (
            (1,16384,0,0,32769),(8192,0,0,0,8192),(0,0,1,0,3),(0,0,0,1,4)))
        self.assertTrue(admitted(rows,24))
        self.assertFalse(preview(rows,0))
        self.assertTrue(preview(rows,1))

    def test_single_gate_fresh_parents_do_not_reuse_sources(self):
        from pivot_risk_gate_data import fresh
        from pivot_risk_experiment import source_seal
        d=fresh()
        self.assertEqual(len(d),24)
        self.assertEqual(source_seal([(i,f,a) for i,f,a,_ in d]),
                         "22afce90dac0623ff21fd22c89bd574a2a5dc792080c31aac9e6516adeaeb68d")
        self.assertTrue(all(admitted(a,24) for i,f,a,k in d))
        self.assertFalse({tuple(sorted(a)) for i,f,a,k in d}&
                         {tuple(sorted(a)) for k in ("held","train") for i,f,a in cases(k)})

    def test_original_independent_fixture_is_eight_certificates(self):
        from audit_pivot_risk_independent import seal
        p=Path(__file__).parent/"fixtures"/"pivot_risk_independent.json"
        d,h=seal(p.read_bytes())
        self.assertEqual(len(d),8)
        self.assertEqual(h["fixture_sha"],"3a1dc28d92a229a35570e287a1be65b7d435743a59800c392bdd49b9ed7829c8")
        self.assertEqual(sum(r[-1] for r in d),1)

    def test_active_enrichment_seals_a_distinct_paired_cohort(self):
        from pivot_risk_active_enrichment import sealed_cases
        from pivot_risk_experiment import source_seal
        d=sealed_cases()
        self.assertEqual(len(d),24)
        self.assertEqual(source_seal([(i,f,a) for i,f,a,_ in d]),
                         "66ea3828e368cb12853f662c52835b02f7e4f89d65e5933368a1b50b73eca2de")
        self.assertFalse({tuple(sorted(a)) for i,f,a,k in d}&
                         {tuple(sorted(a)) for s in ("train","held") for i,f,a in cases(s)})
        self.assertTrue(all(admitted(a,24) for i,f,a,k in d))

    def test_active_pair_collection_prefers_only_observed_complete_branch(self):
        from tempfile import TemporaryDirectory
        import json
        from pivot_risk_active_enrichment import pair_rows
        with TemporaryDirectory() as p:
            a=Path(p)/"test.json"
            win=dict(completed=1,features=[1.0]*FEATURE_DIM)
            loss=dict(completed=0,features=[0.0]*FEATURE_DIM)
            a.write_text(json.dumps(dict(screen_sha256="mock-fixture-no-math",
             records=[dict(id="fixture_active",branches=[loss,win])])))
            d,n=pair_rows([a],active=True)
            self.assertEqual(n,1)
            self.assertEqual(tuple(d["fixture_active"].shape),(1,2,FEATURE_DIM))
            self.assertTrue((d["fixture_active"][0,0]==1.0).all())
