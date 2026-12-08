import unittest


class EventOperatorV37Tests(unittest.TestCase):
    def test_only_adjustment_labels_and_real_path(self):
        import torch
        from neural_temporal_precedence_v34 import Model as V34
        from neural_temporal_event_op_v37 import (
            Model,collate,event_operator_loss,event_operator_targets,
        )

        mask=torch.tensor([[True,True,True,True,True,False]])
        labels=event_operator_targets([[4,0,3,2]],[['+','-','*']],mask)
        self.assertEqual(labels.tolist(),[[0,-1,2,1,-1,-1]])
        logits=torch.zeros(1,6,3,requires_grad=True)
        event_operator_loss(logits,labels).backward()
        self.assertTrue(torch.equal(logits.grad[0,[1,4,5]],torch.zeros(3,3)))
        self.assertTrue(torch.count_nonzero(logits.grad[0,[0,2,3]])>0)
        story=collate(['The hall had 12 bins. The hall got 6 bins this morning. A clerk counted 23 chairs nearby. The hall sent 5 bins at noon. It gained 2 tonight. How many bins were in the hall at noon?'])
        # RNG fork avoids perturbing downstream tests.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3);old=V34()
            torch.manual_seed(3);neutral=Model(correction_weight=0.)
            torch.manual_seed(3);experiment=Model()
        with torch.no_grad():
            neutral_outputs=neutral(**story);old_outputs=old(**story)
            for key,out in old_outputs.items():
                self.assertTrue(torch.equal(out,neutral_outputs[key]),key)
            experiment.depth.weight.zero_();experiment.depth.bias.copy_(torch.tensor([1.,0.]))
        a=experiment(**story,dynamic=True);b=experiment(**story)
        self.assertEqual(a['runtime_steps'],2)
        self.assertNotIn('op3',a)
        self.assertTrue(all(torch.equal(out,b[k]) for k,out in a.items() if torch.is_tensor(out)))
        a['op2'].sum().backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in experiment.event_operator.parameters()))

    def test_short_training_really_keeps_final_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        import subprocess
        import sys
        import torch

        repo=Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as p:
            out=Path(p)/'checkpoint-test'
            res=subprocess.run([sys.executable,str(repo/'train_neural_temporal_event_op_v37.py'),
                '--arm','active','--seed','37','--parents','216','--steps','1','--threads','1','--out',str(out)],
                cwd=repo,capture_output=True,text=True,timeout=25)
            self.assertEqual(res.returncode,0,res.stderr)
            r=json.loads((out/'result.json').read_text())
            n=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
            self.assertEqual([h['step'] for h in r['history']],[1])
            self.assertEqual(n['step'],1)
            self.assertEqual(n['history'],r['history'])
            self.assertTrue(n['optimizer']['state'])
