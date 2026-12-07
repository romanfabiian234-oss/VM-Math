"""Ablate neighbour aggregation on matched short and transitive-edge variants."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch

from graph_rank import MAX,Rank,graphs,tensors,train


def max_aggregate(h,mask):
    z=h[:,None,:,:].expand(-1,mask.shape[-2],-1,-1)
    best=z.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(dim=2)
    return torch.where(mask.any(-1,keepdim=True),best,torch.zeros_like(best))


class MaxRank(Rank):
    def forward(self,a,x,mask,depth):
        m=mask.unsqueeze(-1)
        h=torch.tanh(self.start(x))*m
        f=a!=0
        b=f.transpose(-1,-2)
        for _ in range(depth):
            z=torch.tanh(self.cell(torch.cat((h,max_aggregate(h,b),max_aggregate(h,f),x),-1)))
            h=(.35*h+.65*z)*m
        return self.read(h).squeeze(-1)


def inflate(rows,seed,p):
    rng=random.Random(seed)
    out=[]
    for old,_,mask,y,seq in rows:
        a=old.copy()
        n=len(seq)
        for i,u in enumerate(seq):
            for j,v in enumerate(seq[i+2:],i+2):
                if rng.random()<p:a[u,v]=1
        ins,outs=a.sum(0),a.sum(1)
        x=np.stack([ins/(n-1),outs/(n-1),(ins==0)*mask,(outs==0)*mask,mask*(n/MAX),mask],axis=-1).astype(np.float32)
        out.append((a,x,mask,y,seq))
    return out


@torch.no_grad()
def flags(m,rows):
    a,x,mask,y=tensors(rows)
    rr=m(a,x,mask,4).numpy()
    return [int(np.argsort(v[:len(row[4])],kind="stable").tolist()==row[4]) for v,row in zip(rr,rows,strict=True)]


def run(out,ck):
    started=time.process_time()
    torch.set_num_threads(1)
    data=graphs(981441,504,(3,5),(0,.18,.51))
    bases={"n7":graphs(171994,160,(7,),(0,)),
           "n9":graphs(766809,160,(9,),(0,))}
    panels={label:{k:rows if i==0 else inflate(rows,113001+i,p) for i,(k,p) in enumerate(
        (("chain",0),("medium",.33),("dense",.70)))} for label,rows in bases.items()}
    names={"mean":Rank,"max":MaxRank}
    weights={}
    result={}
    for seed in (7,23,41):
        for mode,cls in names.items():
            model,wall=train(data,seed,4,cls)
            prefix=f"s{seed}_{mode}"
            weights.update({prefix+"_"+k:v.detach().numpy().copy() for k,v in model.state_dict().items()})
            result[prefix]={"train_wall_s":wall}
    np.savez_compressed(ck,**weights)
    with np.load(ck,allow_pickle=False) as z:
        for key,stats in result.items():
            model=names[key.split("_")[1]]()
            model.load_state_dict({k:torch.from_numpy(z[key+"_"+k]) for k in model.state_dict()})
            model.eval()
            outcomes={}
            for label,variants in panels.items():
                tries={k:flags(model,p) for k,p in variants.items()}
                base=tries["chain"]
                outcomes[label]={"exact":{k:sum(a) for k,a in tries.items()},
                                 "paired_vs_chain":{k:Counter(f"{a}->{b}" for a,b in zip(base,r,strict=True))
                                                    for k,r in tries.items() if k!="chain"}}
            stats["results"]=outcomes
    out.write_text(json.dumps({"runs":result,"n_per_cell":160,"cpu_s":time.process_time()-started,
        "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
