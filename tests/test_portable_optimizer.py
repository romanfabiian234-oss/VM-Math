import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import dump,restore


class PortableOptimizerTest(unittest.TestCase):
    def test_exact_resume_and_weight_binding(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            torch.manual_seed(17)
            net=torch.nn.Linear(3,2)
            x=torch.tensor([[1.,2.,-3.]])
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            def train(model,optimizer):
                optimizer.zero_grad(set_to_none=True)
                model(x).square().sum().backward()
                optimizer.step()
            train(net,opt)
            train(net,opt)
            contract={"unit":"portable"}
            save(p/"a.pt",dict(step=2,model=net.state_dict(),optimizer=opt.state_dict(),
                               history=[[1,1.],[2,0.]],contract=contract))
            np.savez(p/"w.npz",**{k:v.detach().numpy() for k,v in net.state_dict().items()},
                     metadata=np.asarray(json.dumps(contract)))
            dump(p/"a.pt",p/"w.npz",p/"adam.npz")
            restore(p/"w.npz",p/"adam.npz",p/"b.pt")
            b=torch.load(p/"b.pt",weights_only=True)
            replay=torch.nn.Linear(3,2)
            replay.load_state_dict(b["model"])
            opt2=torch.optim.AdamW(replay.parameters(),lr=.002)
            opt2.load_state_dict(b["optimizer"])
            self.assertEqual(b["step"],2)
            self.assertEqual(b["history"],[[1,1.],[2,0.]])
            train(net,opt)
            train(replay,opt2)
            for x,y in zip(net.parameters(),replay.parameters(),strict=True):
                self.assertTrue(torch.equal(x,y))
            np.savez(p/"w2.npz",**{k:v.detach().numpy() for k,v in net.state_dict().items()},
                     metadata=np.asarray(json.dumps(contract)))
            with self.assertRaises(ValueError):
                restore(p/"w2.npz",p/"adam.npz",p/"bad.pt")


if __name__=="__main__":
    unittest.main()
