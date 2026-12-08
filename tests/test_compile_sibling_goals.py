import unittest

from compile_sibling_goal_training import compile_pair,strata_met
from learned_gsm_baseline import tokens
from neural_trace_corpus import mentions


class SiblingCompileTest(unittest.TestCase):
    @staticmethod
    def fixtures():
        body="Al has 2 packs with 3 plugs each. Bea has 2 bags with 5 plugs each."
        original=body+" How many plugs are there all together?"
        draft=dict(source_id=1,body=body,queries=["How many plugs does Al have?","How many plugs does Bea have?"],answers=[6,10])
        gold=dict(answers=[6,10],roots=[2,2],tree=["operator",0,
                 ["operator",2,["number",[0,2]],["number",[1]]],
                 ["operator",2,["number",[0,2]],["number",[3]]]])
        d={x:i+4 for i,x in enumerate(sorted(set(tokens(original+" "+" ".join(draft["queries"])))))}
        bind={}
        for path,slot in (("LL",0),("RL",2)):
            sx,_=mentions(original,words=True)[slot]
            sy,_=mentions(body,words=True)[slot]
            bind[path]=dict(slot=slot,original_offsets=sx,body_offsets=sy,
                             original_literal=original[slice(*sx)],body_literal=body[slice(*sy)])
        return original,draft,gold,d,bind

    def test_uses_role_offsets_and_does_not_take_first_alias(self):
        orig,row,proof,dic,bind=self.fixtures()
        with self.assertRaisesRegex(ValueError,"ambiguous_literal_span"):
            compile_pair(orig,row,proof,dic)
        out=compile_pair(orig,row,proof,dic,bind)
        self.assertEqual(out["forms"][0][2],[(2,(0,),(1,))])
        self.assertEqual(out["forms"][1][2],[(2,(2,),(3,))])
        bind["RL"]["body_offsets"]=(0,1)
        with self.assertRaisesRegex(ValueError,"source_or_rewrite_differs"):
            compile_pair(orig,row,proof,dic,bind)

    def test_count_and_diversity_both_required(self):
        self.assertFalse(strata_met({"2/2":50,"0/0":20,"0/2":0}))
        self.assertTrue(strata_met({"2/2":30,"0/0":15,"0/2":15}))
