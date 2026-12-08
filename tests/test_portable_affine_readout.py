from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
import torch

from fit_affine_readout import collect,domain
from portable_affine_readout import dump,restore
from train_neural_affine_register import Register


class PortableAffineReadoutTests(unittest.TestCase):
    def test_small_lbfgs_state_roundtrip_and_wrong_hash(self):
        cfg={"readout_fit":"frozen-float64-LBFGS","tags":(31,5)}
        # Real contracts contain JSON-native strings/ints; state type restoration
        # is tested separately using optimizer values.
        cfg["tags"]=list(cfg["tags"])
        a=torch.ones((2,3),dtype=torch.float64);b=torch.zeros(2,dtype=torch.float64)
        with TemporaryDirectory() as tmp:
            s=Path(tmp)
            np.savez(s/"w.npz",metadata=np.asarray(json.dumps(cfg)),**{"out.weight":a.float().numpy(),"out.bias":b.float().numpy()})
            payload=dict(model={"out.weight":a,"out.bias":b},contract=cfg,step=4,history=[{"ok":True}],
                         optimizer={"state":{0:{"old_dirs":[a.flatten()],"t":(.1,None)}}})
            torch.save(payload,s/"native.pt")
            dump(s/"native.pt",s/"w.npz",s/"restore.npz")
            q=restore(s/"restore.npz",s/"w.npz")
            self.assertEqual(q["contract"],cfg)
            self.assertTrue(torch.equal(q["optimizer"]["state"][0]["old_dirs"][0],a.flatten()))
            self.assertEqual(q["optimizer"]["state"][0]["t"],(.1,None))
            (s/"w.npz").write_bytes(b"new bytes")
            with self.assertRaises(ValueError):
                restore(s/"restore.npz",s/"w.npz")

    def test_feature_capture_is_the_runtime_head_input(self):
        n=Register(width=16,modulus=31,ring="dual-routed").eval()
        inputs,y=domain()
        inp=[v[:19] for v in inputs]
        x,o=collect(n,inp)
        self.assertEqual((len(y),x.shape,o.shape),(3782,(19,16),(19,31)))
        self.assertTrue(torch.allclose(n.out(x).detach(),o))
