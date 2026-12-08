"""Contracts for physical span supervision and query-blind scoring."""
import unittest

from audit_neural_event_edge import candidates_for, exact_coverage, extract_candidates
from vm_neural_event_edge_training_data import development_rows, training_rows


class EventEdgeContractTest(unittest.TestCase):
    def test_source_boundaries_and_equal_values_are_distinct(self):
        story="Theo accepted 12 sacks. Mina accepted 12 sacks."
        c=extract_candidates(story)
        self.assertEqual([story[x["start"]:x["end"]] for x in c["quantities"]],["12","12"])
        e,q=c["events"][0],c["quantities"][0]
        g=dict(event_span=[e["start"],e["end"]],quantity_span=[q["start"],q["end"]])
        r=dict(story=story,query="How many sacks did Theo accept?")
        hit=exact_coverage(r,g,c)
        self.assertIn(("e0","q0"),hit["edges"])
        self.assertNotIn(("e0","q1"),hit["edges"])
        self.assertEqual(candidates_for(r),candidates_for(dict(r,query="How many did Mina accept?")))

    def test_training_siblings_share_observed_candidates_not_labels(self):
        a,b,none=training_rows(37,1)
        self.assertEqual((a["story"],a["events"],a["quantities"]),(b["story"],b["events"],b["quantities"]))
        self.assertEqual(a["links"],none["links"])
        self.assertNotEqual(a["gold_edge"],b["gold_edge"])
        self.assertIsNone(none["gold_edge"])
        self.assertNotEqual(a["story"],development_rows(37,1)[0]["story"])

    def test_source_supervision_never_enters_inference_encoding(self):
        from train_neural_event_edge_linker import encode_row

        r=training_rows(83,2)[0]
        public={k:r[k] for k in ("story","query","events","quantities")}
        self.assertEqual(encode_row(r),encode_row(public))
        self.assertIn("gold",encode_row(r,supervised=True))
        self.assertNotIn("gold",encode_row(r))
