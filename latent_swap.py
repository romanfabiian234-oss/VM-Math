"""Scratch comparison of masked and all-slot latent updates on swaps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch
from torch import nn

MAX=9
VALUES=12
H=16


def episodes(seed,count,widths,lengths):
    r=random.Random(seed)
    ids=np.full((count,MAX),VALUES,np.int64)
    target=ids.copy()
    addresses=np.tile(np.arange(MAX),(count,max(lengths),1))
    touch=np.zeros((count,max(lengths),MAX),bool)
    active=np.zeros((count,max(lengths)),bool)
    for row in range(count):
        n=widths[row%len(widths)]
        l=lengths[(row//len(widths))%len(lengths)]
        ids[row,:n]=r.sample(range(VALUES),n)
        ref=ids[row].copy()
        for j in range(l):
            a,b=r.sample(range(n),2)
            touch[row,j,[a,b]]=True
            addresses[row,j,[a,b]]=[b,a]
            active[row,j]=True
            ref[[a,b]]=ref[[b,a]]
        target[row]=ref
    return tuple(torch.from_numpy(x) for x in (ids,addresses,touch,active,target))


class Memory(nn.Module):
    def __init__(self,hard):
        super().__init__()
        self.table=nn.Embedding(VALUES+1,H,padding_idx=VALUES)
        self.update=nn.Linear(2*H+1,H)
        self.read=nn.Linear(H,VALUES)
        self.hard=hard

    def step(self,h,addr,flags,active,valid):
        other=torch.gather(h,1,addr[:,:,None].expand(-1,-1,H))
        z=torch.tanh(self.update(torch.cat((h,other,flags[:,:,None]),dim=-1)))
        mask=flags if self.hard else active[:,None]&valid
        return torch.where(mask[:,:,None],z,h)

    def forward(self,ids,addr,flags,active):
        h=self.table(ids)
        valid=ids!=VALUES
        for t in range(addr.shape[1]):
            h=self.step(h,addr[:,t],flags[:,t],active[:,t],valid)
        return self.read(h)


def fit(data,hard,seed):
    torch.manual_seed(seed)
    model=Memory(hard)
    opt=torch.optim.AdamW(model.parameters(),lr=.011)
    start=time.perf_counter()
    for _ in range(32):
        for idx in torch.randperm(len(data[0])).split(84):
            a,b,c,d,y=(x[idx] for x in data)
            u=model(a,b,c,d)
            mask=a!=VALUES
            loss=nn.functional.cross_entropy(u[mask],y[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model,time.perf_counter()-start


@torch.no_grad()
def measure(m,env):
    a,b,c,d,y=env
    mask=a!=VALUES
    p=m(a,b,c,d).argmax(-1) if m is not None else a
    hit=(p==y)&mask
    unique=int(sum(len(set(v.tolist()))==int(k.sum()) for v,k in ((r[g],g) for r,g in zip(p,mask,strict=True))))
    return {"n":len(a),"full_memory":int((hit|~mask).all(1).sum()),"correct_slots":int(hit.sum()),
            "slots":int(mask.sum()),"bijection_rows":unique}


def run(out,ck):
    start=time.process_time()
    torch.set_num_threads(1)
    train=episodes(88113,840,(3,5),(1,2,3,4))
    panels={"familiar":episodes(128951,240,(3,5),(1,2,3,4)),
            "new_width":episodes(99142,240,(7,9),(1,2,3,4)),
            "new_length":episodes(170913,240,(7,9),(8,16)),
            "longest":episodes(199944,240,(7,9),(24,32))}
    waves={}
    state={}
    for seed in (7,23,41):
        for hard in (False,True):
            m,w=fit(train,hard,seed)
            key=f"s{seed}_{'unchanged_mask' if hard else 'all_slots'}"
            waves[key]={"train_wall_s":w}
            state.update({key+"_"+k:v.detach().numpy().copy() for k,v in m.state_dict().items()})
    np.savez_compressed(ck,**state)
    with np.load(ck,allow_pickle=False) as z:
        for key,report in waves.items():
            m=Memory("unchanged_mask" in key)
            m.load_state_dict({k:torch.from_numpy(z[key+"_"+k]) for k in m.state_dict()})
            m.eval()
            report["panels"]={p:measure(m,x) for p,x in panels.items()}
    out.write_text(json.dumps({"runs":waves,"ignore_updates":{k:measure(None,p) for k,p in panels.items()},
        "n_train":len(train[0]),"parameters":sum(p.numel() for p in m.parameters()),
        "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},
        sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
