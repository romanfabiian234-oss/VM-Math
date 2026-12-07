"""Second VM-Math experiment: learned residue arithmetic with recurrent composition.

Only the test/training data oracle computes modular operations. The model has
no arithmetic executor, symbolic trace, or pretrained parameters. The syntax
(and which of three arithmetic operations each node requests) is given to both
model variants. This is not natural-language or olympiad mathematics.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import torch
from torch import nn
from torch.nn import functional as F

from train import atomic_npz


def residue(op,a,b,p):
    return torch.where(op==0,a+b,torch.where(op==1,a-b,a*b)).remainder(p)


class Engine(nn.Module):
    def __init__(self, mod, width=96, experts=False):
        super().__init__()
        self.mod,self.experts=mod,experts
        self.project=nn.Linear(2*mod+3,width)
        self.first=nn.ModuleList(nn.Linear(width,width) for _ in range(3 if experts else 1))
        self.out=nn.Linear(width,mod)
    def forward(self, a, b, op):
        h = self.project(torch.cat((a,b,F.one_hot(op,3).float()),dim=-1)).tanh()
        if self.experts:
            # Route each node to one expert without running all experts.
            update=torch.empty_like(h)
            for k,expert in enumerate(self.first):
                mask=op==k
                update[mask]=expert(h[mask])
        else:
            update=self.first[0](h)
        return self.out((h+update).tanh())


def generate(mod, seed, n, depth):
    g=torch.Generator().manual_seed(seed)
    digits=torch.randint(mod,(n,2**depth),generator=g)
    ops=[torch.randint(3,(n,2**(d-1)),generator=g) for d in range(depth,0,-1)]
    y=digits
    for o in ops: y=residue(o,y[:,::2],y[:,1::2],mod)
    return digits,ops,y[:,0]


def eval_tree(m, depth, seed, n, discrete):
    d,ops,y=generate(m.mod,seed,n,depth)
    h=F.one_hot(d,m.mod).float()
    start=time.perf_counter()
    with torch.no_grad():
        for o in ops:
            z=m(h[:,::2],h[:,1::2],o)
            h=F.one_hot(z.argmax(-1),m.mod).float() if discrete else z.softmax(-1)
    return {"depth":depth,"n":n,"correct":int((h[:,0].argmax(-1)==y).sum()),
            "mode":"greedy" if discrete else "latent-probability","forward_s":time.perf_counter()-start,
            "composition_nodes_per_problem":2**depth-1}


def run(args):
    if not 3<=args.mod<=47 or not 1<=args.steps<=3000:
        raise ValueError("experiment size outside configured bounds")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    g=torch.Generator().manual_seed(args.seed+100)
    m=Engine(args.mod,experts=args.experts)
    ops,a,b=torch.cartesian_prod(torch.arange(3),torch.arange(args.mod),torch.arange(args.mod)).T
    train=torch.ones_like(ops,dtype=torch.bool) if args.full else (torch.rand(len(ops),generator=g)>=0.20)
    x1,x2=F.one_hot(a,args.mod).float(),F.one_hot(b,args.mod).float()
    y=residue(ops,a,b,args.mod)
    train_i=torch.where(train)[0]
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.005)
    t,c=time.perf_counter(),time.process_time()
    for _ in range(args.steps):
        i=train_i[torch.randint(len(train_i),(128,),generator=g)]
        loss=F.cross_entropy(m(x1[i],x2[i],ops[i]),y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out={"modulus":args.mod,"seed":args.seed,"steps":args.steps,"experts":args.experts,
         "full_pairs":args.full,"parameters":sum(s.numel() for s in m.parameters()),
         "train_seconds":time.perf_counter()-t,"train_cpu_seconds":time.process_time()-c,
         "last_loss":float(loss.detach()),"peak_rss_mib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    with torch.no_grad():
        guess=m(x1,x2,ops).argmax(-1)
        out["train_pairs"]={"n":int(train.sum()),"correct":int(((guess==y)&train).sum())}
        out["holdout_pairs"]={"n":int((~train).sum()),"correct":int(((guess==y)&~train).sum())}
    out["tree_tests"]=[eval_tree(m,d,18343+d,300,disc) for d in (2,3,4) for disc in (False,True)]
    out["peak_rss_mib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if args.weights:
        # v1 inference weights only; v0 checkpoints include resumable optimizer state.
        schema=json.dumps({"schema":1,"mod":args.mod,"experts":args.experts})
        atomic_npz(args.weights,{"meta":schema,**{k:v.detach().numpy() for k,v in m.state_dict().items()}})
        out["weights_sha256"]=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mod",type=int,default=17)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--experts",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    args=p.parse_args()
    result=run(args)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print({"file":args.out.name,"train":result["train_pairs"],"heldout":result["holdout_pairs"],
           "trees":[(x["depth"],x["mode"],x["correct"]) for x in result["tree_tests"]]})


if __name__=="__main__": main()
