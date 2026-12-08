"""Safety and reproducibility checks for opt-in precision scheduling."""
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import source_seal,unit_first
from width_scheduler_data import cases,width
from width_scheduler_experiment import event_profile,outcome
from width_scheduler_model import BinaryWidthRisk,FEATURE_DIM,conservative_alarm,width_features


class TestWidthScheduler(unittest.TestCase):
    def test_split_is_parent_separate_and_paired(self):
        tr=cases("train");he=cases("held")
        self.assertEqual((len(tr),len(he)),(36,36))
        self.assertEqual(source_seal(he),"1964b8c055da7fdca7b8247302ffc1a328e0a154290da9a73db83a72d83df2a8")
        self.assertFalse({tuple(sorted(r)) for _,_,r in tr}&{tuple(sorted(r)) for _,_,r in he})
        self.assertTrue(all(width(x)<24 for _,_,x in tr+he))
        for a,b in zip(he[::2],he[1::2]):
            self.assertEqual(a[0]+"/perm",b[0])
            self.assertEqual(sorted(a[2]),sorted(b[2]))

    def test_no_data_mutation_no_widen_beyond_cap(self):
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,b,ops,*_=load_stack(p,37)
        raw=((1,16384,32769),(8192,0,8192))
        args=packed(tuple(tuple(map(Q,r)) for r in raw),24)
        initial=tuple(x.copy() for x in args)
        seen=[];raised=[]
        def observe(phase,col,row,w,s,n,d,codes):
            for q in (s,n,d,codes):
                self.assertFalse(q.flags.writeable)
                with self.assertRaises(ValueError):q.setflags(write=True)
            seen.append((phase,w,codes.tolist()))
        def early(phase,col,row,w,cap,s,n,d):
            self.assertGreater(cap,w)
            for q in (s,n,d):self.assertFalse(q.flags.writeable)
            f=width_features(phase,col,row,w,cap,s,n,d)
            self.assertEqual(f.shape,(FEATURE_DIM,))
            self.assertTrue(np.isfinite(f).all())
            risk=BinaryWidthRisk()(torch.as_tensor(f[None]))
            self.assertTrue(torch.isfinite(risk).all())
            raised.append(conservative_alarm(phase,col,row,w,cap,s,n,d));return True
        a=gauss(*args,b,ops,unit_first,promote_to=30,operation_observer=observe)
        self.assertEqual(event_profile(a)["failed_attempts"],1)
        self.assertIn(24,[z[1] for z in seen]);self.assertIn(30,[z[1] for z in seen])
        seen.clear()
        z=gauss(*args,b,ops,unit_first,promote_to=30,precision_select=early,operation_observer=observe)
        self.assertEqual(len(raised),1)
        self.assertEqual(event_profile(z)["failed_attempts"],0)
        self.assertEqual(event_profile(z)["early"],1)
        self.assertEqual(outcome(a),outcome(z))
        self.assertTrue(verify(args,a)["ok"]);self.assertTrue(verify(args,z)["ok"])
        z["early_promotions"]=[(0,"eliminate",1,23,30)]
        self.assertFalse(verify(args,z)["ok"])
        for x,y in zip(initial,args):np.testing.assert_array_equal(x,y)

    def test_shadow_commits_only_values_that_fit_and_rejects_forged_width(self):
        from learned_gauss_width_shadow import gauss_shadow
        from width_shadow_certificate import verify_shadow
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,b,ops,*_=load_stack(p,37)
        for f,k,m,old in (("transient",4096,4097,(1<<24)-2),
                          ("persistent",4096,4097,0),("too_wide",65536,65537,0)):
            args=packed(tuple(tuple(map(Q,r)) for r in ((1,k,1),(m,old,m))),24)
            a=gauss(*args,b,ops,unit_first,promote_to=30)
            z=gauss_shadow(*args,b,ops,unit_first,cap=30)
            self.assertEqual(a["status"],z["status"])
            self.assertEqual(outcome(a),outcome(z))
            self.assertTrue(verify_shadow(args,z,30)["ok"],f)
            self.assertTrue(z["shadow_events"])
            expect=30 if f=="persistent" else 24
            self.assertEqual(z["width"],expect)
            z["shadow_events"][0]["attempt_width"]=29
            self.assertFalse(verify_shadow(args,z,30)["ok"])

    def test_exact_stress_remains_distinct_from_sampled_held(self):
        from audit_width_shadow import stress
        x=stress()
        self.assertEqual(len(x),24)
        self.assertEqual({f for _,f,_ in x},{"local_only","persistent","too_wide","easy"})
        self.assertTrue(all(width(a)<25 for _,_,a in x))
