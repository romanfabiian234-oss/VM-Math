import hashlib
import json
from pathlib import Path
import unittest

from inverse_language_experiment import analyze, pack
from inverse_language_oracle_audit import exact_equation
from vm_inverse_language_candidates import enumerate_candidates
from vm_inverse_language_open import candidates
from vm_inverse_language_ranker import build_vocab, encode_row


class InverseLanguageTest(unittest.TestCase):
    def test_unknown_count_noun_keeps_original_coordinates(self):
        t="The plant delivered 18 hinges in 6 hours. What was its output in hinges per hour? A precise fraction is allowed."
        self.assertEqual(enumerate_candidates(t)["status"],"refused")
        out=candidates(t)
        self.assertEqual(out["status"],"ok")
        self.assertEqual(len(out["candidates"]),1)
        self.assertEqual([t[x["start"]:x["end"]] for x in out["spans"]],["18 hinges","6 hours"])
        c=out["candidates"][0];self.assertEqual(exact_equation(c["equation"]),("unique",3))
        self.assertEqual(out["target"]["item_unit"],"hinges")
        self.assertEqual(out["target"]["dimension"],"rate")

    def test_language_refusal_is_a_distinct_candidate_not_an_arithmetic_op(self):
        text="A line packs 5 boxes per hour. It ran for 7 hours. How many boxes did it pack?"
        r=pack({"text":text},candidates(text),abstain=True)
        v=build_vocab([r])
        _,target,rows,_=encode_row(r,v)
        self.assertEqual(rows[-1],([target],[8]))
        r["candidates"][0]["edges"][0]=[4,0]
        with self.assertRaises(ValueError):encode_row(r,v)

    def test_shadow_open_scope_does_not_convert_incompatible_units(self):
        x=candidates("A line makes 4 bolts per hour. It runs 8 minutes. How many bolts does it make?")
        self.assertEqual(x["status"],"refused")
        self.assertEqual(x["reason"],"no_compatible_roles")

    def test_frozen_panels_match_preflight_artifacts(self):
        fixtures=Path(__file__).resolve().parent/"fixtures"
        for name,checksum,covered,open_mode in (
            ("independent","16d1ab5230f87115a0abb72292ac19ff0e95008c748e933c32cb2386d3546ea4",9,False),
            ("novel","44ba6a3e930607af0d39f573fcf6dde44b55774ede0ead215f9c1dbc2854df3b",24,True)):
            raw=(fixtures/f"vm_inverse_language_{name}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),checksum)
            counts,_,_=analyze(json.loads(raw),open_mode)
            self.assertEqual(counts["positives"],24)
            self.assertEqual(counts["covered"],covered)

    def test_counterexamples_share_question_numeric_facts_and_candidate_forms(self):
        import re
        fixtures=Path(__file__).resolve().parent/"fixtures"
        raw=(fixtures/"vm_inverse_language_counterfactual.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "d6ea3cec0c0f5f7f9554bbc91a9c95ca4ce98d5ed4acb9fc770a02faf64b7d65")
        data=json.loads(raw)
        for a,b in zip(data[::2],data[1::2],strict=True):
            self.assertEqual(a["parent"],b["parent"])
            self.assertEqual(re.findall(r"[0-9]+",a["text"]),re.findall(r"[0-9]+",b["text"]))
            q=lambda x:x["text"].rsplit(".",1)[-1]
            self.assertEqual(q(a),q(b))
            self.assertEqual([v["equation"] for v in candidates(a["text"])["candidates"]],
                             [v["equation"] for v in candidates(b["text"])["candidates"]])

    def test_matched_margin_has_the_same_positives_and_a_permuted_negative_comparator(self):
        import torch
        from vm_inverse_language_counterfit import PAIR_COUNT, _support_margin
        w=PAIR_COUNT
        v=torch.stack((torch.arange(2*w,dtype=torch.float32),torch.zeros(2*w)),dim=1)
        valid=torch.ones_like(v,dtype=torch.bool)
        gold=torch.cat((torch.zeros(w,dtype=torch.long),torch.ones(w,dtype=torch.long)))
        M,m,p,n=_support_margin(v,valid,gold,"matched",3)
        C,c,pp,nn=_support_margin(v,valid,gold,"permuted",3)
        self.assertTrue(torch.equal(p,pp) and torch.equal(n,nn))
        self.assertTrue(torch.equal(m,p-n) and torch.equal(c,p-n.roll(3)))
        self.assertGreater(float(C),float(M))
