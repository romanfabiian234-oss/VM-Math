from collections import Counter
from pathlib import Path
import unittest

import numpy as np
import torch

from train_value_support_verifier import external,threshold,training
from value_support_data import sample,vocabulary
from value_support_verifier import Support,features,to_candidates


class TestValueSupportVerifier(unittest.TestCase):
    def test_matched_goals_switch_source_not_quantities_or_index(self):
        v=vocabulary()
        loc=Counter()
        for i in range(16):
            a,b,bad=sample(864,i,"train")
            self.assertEqual(a.rows,b.rows)
            self.assertEqual(a.values,b.values)
            self.assertNotEqual(a.gold,b.gold)
            self.assertNotEqual(a.text,b.text)
            self.assertIsNone(bad.gold)
            for r in(a,b):
                _,q,_,nums,sp=features(r.text,r.names,v)
                self.assertGreater(q.sum(),1)
                z=to_candidates(r.rows,sp)
                self.assertEqual(len(z),16)
                self.assertTrue(all(tuple(nums[k] for k in u)==r.values for u in z))
                loc[r.rows.index(r.gold)]+=1
        self.assertGreater(len(loc),8)

    def test_external_has_no_pruned_answer_lattice(self):
        p=Path(__file__).parent/"fixtures"/"vm_role_verifier_independent.json"
        d=external(p.read_bytes(),vocabulary())
        self.assertEqual(len(d),16)
        self.assertEqual(sum(r.gold is not None for r in d),12)
        self.assertTrue(all(r.gold in r.rows for r in d if r.gold))
        self.assertEqual(len({x.pair for x in d}),16)
        self.assertGreater(max(len(x.rows) for x in d),6)

    def test_finite_direct_entrypoint_and_padding(self):
        v=vocabulary();x,q,z,truth,hard=training(37,1,v)
        torch.manual_seed(37)
        m=Support(len(v))
        scores=m(x,q,z)
        self.assertEqual(tuple(scores.shape),(9,16))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue((scores[z[...,0].lt(0)]==-1e4).all())
        self.assertTrue((truth[truth.ge(0)]!=hard[truth.ge(0)]).all())
        scores[z[...,0].ge(0)].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_threshold_is_constrained_by_false_support(self):
        a,b,negative=sample(37,12,"dev")
        q=[(a,(.40,a.gold,a.values)),(b,(.30,b.gold,b.values)),(negative,(.35,a.gold,a.values))]
        self.assertEqual(threshold(q),.40)
        q[2]=(negative,(.99,a.gold,a.values))
        self.assertGreater(threshold(q),.99)

    def test_scope_features_preserve_exact_offsets_under_unseen_cues(self):
        from value_scope_verifier import ScopeSupport,scoped_features
        v=vocabulary();a,b,_=sample(924,8,"cue")
        x,q,_,nums,sp=scoped_features(a.text,a.names,v,"aligned")
        y,w,_,numy,sy=scoped_features(b.text,b.names,v,"aligned")
        self.assertEqual(nums,numy)
        self.assertEqual(sp,sy)
        self.assertTrue((x[q==0]//len(v)!=y[w==0]//len(v)).any())
        for r in (a,b):
            z,t,_,_,end=scoped_features(r.text,r.names,v,"erased")
            self.assertEqual(sp,end)
            self.assertEqual(t.sum(),q.sum())
            self.assertTrue(set(z[t==0]//len(v))<={0,8})
        q=torch.as_tensor(q[None]);z=torch.as_tensor(to_candidates(a.rows,sp)[None])
        o=ScopeSupport(len(v))(torch.as_tensor(x[None]),q,z)
        self.assertEqual(tuple(o.shape),(1,16))
        self.assertTrue(torch.isfinite(o).all())

    def test_role_unrestricted_lattice_adds_unequal_semantics_and_preserves_gold(self):
        from audit_value_scope_proposals import typed_lattice
        a,_,bad=sample(479,10,"cue");v=vocabulary()
        p=typed_lattice(a,v)
        self.assertGreater(len(p.rows),len(a.rows))
        self.assertIn(a.gold,p.rows)
        self.assertEqual(len(p.rows),len(set(p.rows)))
        self.assertTrue(all(len(set(s))==4 for s in p.rows))
        self.assertIsNone(typed_lattice(bad,v).gold)

    def test_exactly_six_independently_authored_numeric_counterfactual_pairs(self):
        from audit_value_scope_pairs import prepare
        p=Path(__file__).parent/"fixtures"/"vm_role_context_pair_independent.json"
        rows,ids,seal=prepare(p.read_bytes())
        self.assertEqual(seal["pairs"],6)
        self.assertEqual(seal["negative"],4)
        self.assertEqual(len(rows),len(ids))
        self.assertTrue(all(r.gold in r.rows for r in rows if r.gold))

    def test_matched_mixture_supports_same_truth_and_real_off_role_negatives(self):
        from train_value_mixture import batch
        from value_mixture_data import vocabulary
        v=vocabulary()
        xa,qa,za,ya=batch(37,7,v,"role_restricted")
        xb,qb,zb,yb=batch(37,7,v,"mixed_hard")
        self.assertTrue(torch.equal(xa,xb))
        self.assertTrue(torch.equal(qa,qb))
        self.assertTrue(torch.equal(ya.ge(0),yb.ge(0)))
        for i in range(len(ya)):
            a=set(map(tuple,za[i].tolist()));b=set(map(tuple,zb[i].tolist()))
            self.assertEqual(len(a),len(b))
            self.assertNotEqual(a,b)
            if ya[i]>=0:self.assertTrue(torch.equal(za[i,ya[i]],zb[i,yb[i]]))

    def test_auxiliary_role_forward_and_supervised_gradient(self):
        from train_value_mixture import batch
        from value_mixture_data import vocabulary
        from value_role_aux import RoleAux,role_auxiliary
        from value_word_binder import pointer_mask
        v=vocabulary();m=RoleAux(len(v));x,q,z,y=batch(83,9,v,"mixed_hard")
        p,raw=m.forward_with_roles(x,q,z)
        self.assertEqual(tuple(p.shape),tuple(z.shape[:-1]))
        bare=x%len(v);u=torch.where(bare.eq(4),1,torch.where(bare.eq(5),2,0))
        loss=role_auxiliary(raw,z[torch.arange(len(z)),y.clamp(min=0)],y.ge(0),pointer_mask(u))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(m.role_location[0].weight.grad)
