"""From-scratch cyclic phase embeddings; opaque labels and group-held-out pairs."""
from __future__ import annotations
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train import atomic_npz


class Phase(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.angle=nn.Parameter((torch.rand(n,k)-.5)*6.283185307179586)
    def prototypes(self):
        return torch.polar(torch.ones_like(self.angle),self.angle)
    @staticmethod
    def compose(a,b,sub):
        return a*torch.where(sub[...,None],b.conj(),b)
    def read(self,x,z):
        return (x.real @ z.real.T + x.imag @ z.imag.T)*(35/x.shape[-1])
    def forward(self,a,b,sub):
        z=self.prototypes()
        return self.read(self.compose(z[a],z[b],sub),z)


class Dense(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.emb=nn.Embedding(n,k)
        self.f=nn.Sequential(nn.Linear(2*k+1,64),nn.GELU(),nn.Linear(64,n))
    def forward(self,a,b,sub):
        return self.f(torch.cat((self.emb(a),self.emb(b),sub.float()[...,None]),-1))


def benchmark(n, problem_seed=None):
    # The model sees only permuted symbols. Numeric arithmetic here is oracle only.
    problem_seed=1729+n if problem_seed is None else problem_seed
    generator=torch.Generator().manual_seed(problem_seed)
    perm=torch.randperm(n,generator=generator)
    hold=torch.rand((n,n),generator=generator)<.27
    low,high=torch.meshgrid(torch.arange(n),torch.arange(n),indexing='ij')
    held=hold[torch.minimum(low,high),torch.maximum(low,high)]
    table=torch.stack([(low+high)%n,(low-high)%n])[:,torch.argsort(perm)][:,:,torch.argsort(perm)]
    table=perm[table]
    ops,a,b=torch.cartesian_prod(torch.arange(2),torch.arange(n),torch.arange(n)).T
    train=~held[a,b]
    meta={'n':n,'symbols_seed':problem_seed,'group_split':'same unordered pair for both ops and directions','held':int((~train).sum())}
    return ops.bool(),a,b,table[ops.long(),a,b],train,table,meta


def tree_eval(m,table,depth,src):
    nodes=src
    digits=torch.randint(len(table[0]),(512,2**depth),generator=torch.Generator().manual_seed(620+depth))
    ops=[torch.randint(2,(len(digits),2**k),generator=torch.Generator().manual_seed(723+k+depth)).bool() for k in range(depth-1,-1,-1)]
    gold=digits
    for sub in ops: gold=table[sub.long(),gold[:,::2],gold[:,1::2]]
    t=time.perf_counter()
    if isinstance(m,Phase) and nodes.startswith("latent"):
        p=m.prototypes()
        val=p[digits]
        for layer,sub in enumerate(ops,1):
            val=m.compose(val[:,::2],val[:,1::2],sub)
            if nodes=="latent-project2" and layer%2==0 and layer<depth:
                val=p[m.read(val,p).argmax(-1)]
        pred=m.read(val[:,0],p).argmax(-1)
    else:
        val=digits
        for sub in ops: val=m(val[:,::2],val[:,1::2],sub).argmax(-1)
        pred=val[:,0]
    return {"depth":depth,"route":nodes,"correct":int((pred==gold[:,0]).sum()),"n":len(digits),"forward_seconds":time.perf_counter()-t}


def run(n,k,seed,kind,steps,weights=None):
    s,a,b,y,train,table,meta=benchmark(n)
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+313)
    m=Phase(n,k) if kind=="phase" else Dense(n,k)
    indices=train.nonzero().flatten()
    opt=torch.optim.Adam(m.parameters(),lr=.035 if kind=="phase" else .006)
    t,c=time.perf_counter(),time.process_time()
    for _ in range(steps):
        j=indices[torch.randint(len(indices),(192,),generator=rng)]
        loss=F.cross_entropy(m(a[j],b[j],s[j]),y[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result=meta|{"model":kind,"rank":k,"seed":seed,"steps":steps,"weight_params":sum(p.numel() for p in m.parameters()),
                 "train_wall_s":time.perf_counter()-t,"train_cpu_s":time.process_time()-c,"final_loss":float(loss.detach())}
    with torch.no_grad():
        right=m(a,b,s).argmax(-1)==y
        result|={"fit":{"correct":int((right&train).sum()),"n":int(train.sum())},
                 "unseen_pairs":{"correct":int((right&~train).sum()),"n":int((~train).sum())},
                 "trees":[tree_eval(m,table,d,r) for d in (2,4,6)
                          for r in (("greedy","latent","latent-project2") if kind=="phase" else ("greedy",))]}
    result["peak_rss_mib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if weights is not None:
        atomic_npz(weights,{"meta":json.dumps({"schema":1,**meta,"kind":kind,"rank":k,"seed":seed}),
                            **{key:p.detach().numpy() for key,p in m.state_dict().items()}})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mod",type=int,choices=(17,31,61),default=17)
    p.add_argument("--steps",type=int,default=950)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights-dir",type=Path)
    args=p.parse_args()
    if not 1<=args.steps<=2500: p.error("bounded steps required")
    torch.set_num_threads(1)
    results=[]
    for seed in (7,23,47):
        for kind,k in (("dense",8),("phase",1),("phase",8)):
            path=args.weights_dir/f"group-{args.mod}-{kind}{k}-{seed}.npz" if args.weights_dir else None
            row=run(args.mod,k,seed,kind,args.steps,path)
            results.append(row)
            args.out.write_text(json.dumps({"mod":args.mod,"trials":results},indent=2)+"\n")
            print(kind,k,seed,row["unseen_pairs"],[(z["depth"],z["route"],z["correct"]) for z in row["trees"]],flush=True)


if __name__=="__main__": main()
