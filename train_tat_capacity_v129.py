"""Use the previously reserved fold 2 with a capacity-matched independent control."""
import argparse
from pathlib import Path
from torch import nn
import train_tat_plan_v124 as v
from train_tat_multiset_v128 import Joint

class Widened(v.Model):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.Linear(v.Q+4*v.FEAT,70),nn.Tanh(),nn.Linear(70,24))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','train'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--arm',choices=('joint','widened'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();a.fold=2
    if '--joint-' not in a.out.name and a.arm not in a.out.name:raise ValueError('output must encode model arm')
    v.Model=Joint if a.arm=='joint' else Widened
    v.__file__=__file__
    v.run(a)
