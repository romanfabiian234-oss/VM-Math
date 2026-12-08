"""Structural checks for the matched word alignment diagnostic."""
import unittest

import numpy as np

from audit_neural_event_edge_development import renamed_story
from train_neural_event_word_alignment import aligned_encode
from vm_neural_event_edge_training_data import development_rows,training_rows


class EventWordAlignmentTest(unittest.TestCase):
    def test_permutation_changes_alignment_but_not_observable_geometry(self):
        row=training_rows(37,2)[0]
        x=aligned_encode(row,"aligned")
        y=aligned_encode(row,"permuted")
        self.assertEqual(x["edge_ids"],y["edge_ids"])
        np.testing.assert_array_equal(x["word_features"].sum(axis=1),y["word_features"].sum(axis=1))
        np.testing.assert_array_equal(x["word_geometry"],y["word_geometry"])
        self.assertFalse(np.array_equal(x["word_features"],y["word_features"]))

    def test_candidate_subset_cannot_create_label_shaped_input(self):
        base=training_rows(83,2)[0]
        a=aligned_encode(base,"aligned");b=aligned_encode(dict(base,edges=[base["gold_edge"]]),"aligned")
        self.assertEqual(a["edge_ids"],b["edge_ids"])
        self.assertGreater(len(a["edge_ids"]),1)
        np.testing.assert_array_equal(a["word_features"],b["word_features"])

    def test_rename_preserves_number_identity_and_all_physical_candidates(self):
        row=development_rows(37,3)[0]
        r=renamed_story(row)
        self.assertNotEqual(row["story"],r["story"])
        pick=lambda x:[x["story"][q["start"]:q["end"]] for q in x["quantities"]]
        self.assertEqual(pick(row),pick(r))
        self.assertEqual(aligned_encode(row,"aligned")["edge_ids"],
                         aligned_encode(r,"aligned")["edge_ids"])
