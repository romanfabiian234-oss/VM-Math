"""Focused sampler/checkpoint tests, no authentic or held source access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import dump,restore
from train_neural_final_action_balanced_v57 import BATCH,Model,action_loss,build_sampler,collate,draw_rows


def make(idx,n,op,side):
    facts=" ".join(f"A counter reads {9+i}." for i in range(n))
    return dict(prompt=f"{facts} What is the amount?",prefix_value=30,final_number_index=idx,
                operation=op,prefix_is_left=side,expected=0,depth=2)


def small_rows():
    rows=[]
    for op,side in (("add",True),("mul",False),("sub",True),("sub",False)):
        rows.extend([make(0,1,op,side)]*3)
        rows.extend([make(0,3,op,side)]*2)
        rows.extend([make(1,3,op,side)]*3)
        rows.extend([make(2,3,op,side)]*12)
    return rows


class SamplerTests(unittest.TestCase):
    def test_v55_draw_and_active_schedule_invariant(self):
        groups,pools,stats=build_sampler(small_rows())
        for seed in (37,83):
            for step in range(1,15):
                uniform=draw_rows("uniform",seed,step,groups,pools)
                active=draw_rows("balanced",seed,step,groups,pools)
                old=np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,len(groups),BATCH)
                self.assertTrue(np.array_equal(uniform,old))
                self.assertTrue(np.array_equal(active,draw_rows("balanced",seed,step,groups,pools)))
                self.assertEqual([groups[i] for i in active],[groups[i] for i in old])
                self.assertTrue(all(i%20>=3 for i in active))
        self.assertEqual(stats["singleton_rows"],12)
        self.assertEqual(stats["informative_rows"],68)
        self.assertGreater(stats["active_ess"],0)
        self.assertLess(stats["active_ess"],stats["informative_rows"])
        for r in stats["strata"]:
            self.assertLess(r["balanced_rank_mass"]["last"],r["rank_counts"]["last"]/r["count"])
            self.assertAlmostEqual(sum(r["balanced_rank_mass"].values()),1.)

    def test_missing_informative_group_refuses(self):
        with self.assertRaises(ValueError):
            build_sampler([make(0,1,"sub",False),make(0,2,"sub",True)])

    def test_public_optimizer_exact_synthetic_next_update(self):
        torch.manual_seed(37)
        m=Model()
        o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
        x,y=collate([make(1,3,"add",True),make(0,2,"sub",False)],arm="full",supervised=True)
        def step(net,opt):
            loss,_=action_loss(net(**x),y,x["num_mask"])
            opt.zero_grad(set_to_none=True);loss.backward();nn=torch.nn
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            return loss.detach()
        step(m,o)
        with TemporaryDirectory() as d:
            p=Path(d);cfg={"schema":"v57-synthetic-io-contract"}
            save(p/"native.pt",dict(step=1,model=m.state_dict(),optimizer=o.state_dict(),
                                    rng=torch.get_rng_state(),history=[],contract=cfg))
            np.savez_compressed(p/"weights.npz",metadata=np.asarray(json.dumps(cfg)),
                                **{k:v.detach().numpy() for k,v in m.state_dict().items()})
            dump(p/"native.pt",p/"weights.npz",p/"optimizer.npz")
            restore(p/"weights.npz",p/"optimizer.npz",p/"restored.pt")
            restored=torch.load(p/"restored.pt",map_location="cpu",weights_only=True)
            n=Model();n.load_state_dict(restored["model"])
            no=torch.optim.AdamW(n.parameters(),lr=.003,weight_decay=.01)
            no.load_state_dict(restored["optimizer"])
            torch.set_rng_state(restored["rng"])
            self.assertTrue(torch.equal(step(m,o),step(n,no)))
            for a,b in zip(m.state_dict().values(),n.state_dict().values(),strict=True):
                self.assertTrue(torch.equal(a,b))


if __name__=="__main__":
    unittest.main()
