"""Post-hoc oracle-scale counterfactual; not a validated inference fix."""
from argparse import ArgumentParser
import hashlib,json
from pathlib import Path
from time import process_time
import torch
from audit_finqa_transfer_v130 import prepare,Joint,Widened,v
from experiment_queue import atomic

class DirectOnly(torch.nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net
    def rank(self,x):return self.net.rank(x)
    def forward(self,*args):
        out=list(self.net(*args))
        out[3]=torch.zeros_like(out[3])
        out[3][:,0]=1
        return tuple(out)

def run(a):
    t=process_time();torch.set_num_threads(a.threads)
    panel,scope=prepare(a)
    if not scope['qualifying']:raise ValueError('wrong scope')
    results={}
    for arm,cls in [('joint',Joint),('widened',Widened)]:
        for seed in (37,83):
            root=a.state/f'v129-capacity-{arm}-{seed}'
            receipt=json.loads((root/'result.json').read_bytes())
            w=root/'weights.pt'
            if hashlib.sha256(w.read_bytes()).hexdigest()!=receipt['weights_sha256']:
                raise ValueError('wrong frozen weights')
            net=cls().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():results[f'{arm}-{seed}']=v.scored(DirectOnly(net).eval(),panel)
    atomic(a.out,dict(held=len(panel),results=results,cpu_seconds=process_time()-t,
                      scope='forced true scale on every row of a known direct-scale cohort, diagnostic only'))

if __name__=='__main__':
    p=ArgumentParser()
    for key in ('out','finqa','tat','state'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    run(p.parse_args())
