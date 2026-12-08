"""Checkpoint-free audit accounting checks."""

import unittest

from audit_neural_ordinal_bounded_decode import check_pair, next32, read_trace


class OrdinalBoundedDecodeAuditTest(unittest.TestCase):
    def test_next32_strictly_straddles_ties_and_zero(self):
        for x in (-31.5, -0.5, 0, 0.5, 31.5):
            self.assertLess(next32(x,False),x)
            self.assertGreater(next32(x,True),x)

    def test_receipts_do_not_invent_decoder_work_after_guard_abort(self):
        case=read_trace([{"latent_center":1.25,"ordinal_scale":3.0},{"branch":True}],
                        family="learned:test",source_id="row")
        self.assertEqual(len(case),1)
        self.assertEqual((case[0]["step"],case[0]["source_id"]),(1,"row"))
        with self.assertRaises(ValueError):
            read_trace([{"latent_center":0.2}],family="learned:test")

    def test_parity_mismatch_and_work_accounted_separately_from_timers(self):
        def grid(x,s,cap,threshold):
            return dict(status="ok",choice=0,accepted=True,scored=63,
                        grid_scores=63,fell_back=False)
        def bounded(x,s,cap,threshold):
            return dict(status="ok",choice=int(x),accepted=True,scored=7,
                        tail_expm1_evaluations=2,fell_back=False)
        rows=[dict(family="test",center=x,scale=1,cap=31,threshold=.50) for x in (0,1)]
        r=check_pair(grid,bounded,rows,repeats=2)
        self.assertFalse(r["gate_exact_decision"])
        z=r["results"]["total"]
        self.assertEqual((z["decision_changes"],z["acceptance_parity"]),(1,2))
        self.assertEqual((z["baseline_scored"],z["candidate_scored"]),(126,14))
        self.assertEqual(z["candidate_tail_expm1"],4)
        self.assertEqual(len(r["timing"]["total"]["grid"]),2)


if __name__=="__main__":
    unittest.main()
