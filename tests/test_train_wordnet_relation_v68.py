"""Focused V68 matched-control tests with invented lexical examples only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import dump,restore

from neural_wordnet_relation_v68 import Model,collate,known_token_set
from train_wordnet_relation_v68 import BATCH,draw_rows,pair_units,prepare,shuffled_labels


def example(parent,a,b,c,pos="n"):
    return [dict(parent=parent,left=a,right=b,label=1,pos=pos),
            dict(parent=parent,left=a,right=c,label=0,pos=pos)]


class RelationContractTests(unittest.TestCase):
    def test_balanced_draws_and_control_preserve_anchor_counts(self):
        raw=example("one","orchard","grove","engine")+example("two","walking","strolling","arriving","v")
        dev=example("test","bough","branch","rock")
        train,_,_,summary=prepare(raw,dev)
        self.assertEqual(summary["canonical_pair_overlap"],0)
        groups=pair_units(raw,train)
        for seed in (37,83):
            for step in (1,400,800):
                ids=draw_rows(groups,seed,step)
                self.assertTrue(np.array_equal(ids,draw_rows(groups,seed,step)))
                self.assertEqual(len(ids),BATCH)
                target=np.asarray([train[i][1] for i in ids],dtype=np.uint8)
                control=shuffled_labels(target,seed,step)
                self.assertFalse(np.array_equal(control,target))
                np.testing.assert_array_equal(target.reshape(-1,2).sum(-1),control.reshape(-1,2).sum(-1))
                self.assertEqual(int(control.sum()),BATCH//2)
                for a,b in ids.reshape(-1,2):
                    self.assertEqual(raw[a]["parent"],raw[b]["parent"])

    def test_swapped_canonical_pair_rejected_across_splits(self):
        a=example("t","rose","flower","stone")
        b=example("d","Flower","rose","sand")
        with self.assertRaisesRegex(ValueError,"overlapping canonical lexical pair"):
            prepare(a,b)

    def test_synthetic_binary_logits_have_matched_init_and_finite_gradients(self):
        pairs=[("orchard","grove"),("orchard","engine")]
        vocab=known_token_set(("orchard","grove","engine"))
        x=collate(pairs,known_words=vocab)
        y=torch.tensor([1.,0.])
        n=collate([p[::-1] for p in pairs],known_words=vocab)
        devices=[]
        for goal in (y,y.flip(0)):
            torch.manual_seed(37);m=Model(use_chars=True)
            z=m(**x)
            self.assertTrue(torch.equal(z,m(**n)))
            devices.append(tuple(v.detach().clone() for v in m.state_dict().values()))
            torch.nn.functional.binary_cross_entropy_with_logits(z,goal).backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(*devices,strict=True)))


    def test_public_optimizer_reproduces_next_synthetic_update(self):
        torch.manual_seed(37)
        a=Model(use_chars=True); opt=torch.optim.AdamW(a.parameters(),lr=.003,weight_decay=.01)
        x=collate([("orchard","grove"),("orchard","engine")])
        y=torch.tensor([1.,0.])

        def update(model,optimizer):
            z=model(**x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            return loss.detach()
        update(a,opt)
        with TemporaryDirectory() as tmp:
            p=Path(tmp); contract={"schema":"synthetic-v68"}
            save(p/"native.pt",dict(step=1,model=a.state_dict(),optimizer=opt.state_dict(),
                                    rng=torch.get_rng_state(),history=[],contract=contract))
            np.savez_compressed(p/"weights.npz",metadata=np.asarray(json.dumps(contract)),
                                **{k:v.detach().numpy() for k,v in a.state_dict().items()})
            dump(p/"native.pt",p/"weights.npz",p/"optimizer.npz")
            restore(p/"weights.npz",p/"optimizer.npz",p/"restored.pt")
            q=torch.load(p/"restored.pt",map_location="cpu",weights_only=True)
            b=Model(use_chars=True);b.load_state_dict(q["model"])
            other=torch.optim.AdamW(b.parameters(),lr=.003,weight_decay=.01)
            other.load_state_dict(q["optimizer"])
            torch.set_rng_state(q["rng"])
            self.assertTrue(torch.equal(update(a,opt),update(b,other)))
            self.assertTrue(all(torch.equal(v,w) for v,w in zip(a.state_dict().values(),b.state_dict().values(),strict=True)))


if __name__=="__main__":
    unittest.main()
