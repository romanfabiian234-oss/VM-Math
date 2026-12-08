import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from portable_optimizer import dump, restore
from verify_neural_event_edge_checkpoints import same


class TestPortableCPUState(unittest.TestCase):
    def test_old_and_rng_checkpoints_roundtrip(self):
        for seed in (None, 37):
            with self.subTest(seed=seed), TemporaryDirectory() as d:
                p=Path(d)
                model=torch.nn.Linear(2,1)
                opt=torch.optim.AdamW(model.parameters())
                model(torch.ones(1,2)).sum().backward()
                opt.step()
                contract={"recipe":"cpu_rng_test"}
                state=dict(step=1, model=model.state_dict(), optimizer=opt.state_dict(), contract=contract, history=[])
                if seed is not None:
                    state["rng"]=torch.Generator().manual_seed(seed).get_state()
                    state["warmup_metrics"]={"steps":1200,"cpu_seconds":1.5,"tensors":["word","char"]}
                torch.save(state,p/"native.pt")
                np.savez_compressed(p/"weights.npz",metadata=np.asarray(json.dumps(contract)),
                                     **{k:v.numpy() for k,v in model.state_dict().items()})
                dump(p/"native.pt",p/"weights.npz",p/"optimizer.npz")
                restore(p/"weights.npz",p/"optimizer.npz",p/"restored.pt")
                restored=torch.load(p/"restored.pt",weights_only=True,map_location="cpu")
                self.assertTrue(same(restored,state))
