"""Train invariance to redundant edges under matched data and compute."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

from graph_aggregation import inflate
from graph_rank import Rank,graphs,tensors


def train(base,edited,seed,reg):
    torch.manual_seed(seed)
    a,x,m,y=tensors(base)
    b,u,_,v=tensors(edited)
    if not torch.equal(y,v):
        raise ValueError("paired labels changed")
    model=Rank()
    opt=torch.optim.AdamW(model.parameters(),lr=.012)
    start=time.perf_counter()
    for _ in range(40):
        for ids in torch.randperm(len(a)).split(84):
            mask=m[ids]
            p=model(a[ids],x[ids],mask,4)[mask]
            q=model(b[ids],u[ids],mask,4)[mask]
            target=y[ids][mask]
            loss=(nn.functional.smooth_l1_loss(p,target)+nn.functional.smooth_l1_loss(q,target))*.5
            consistency=(p-q).square().mean()
            loss=loss+reg*consistency
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model,time.perf_counter()-start


@torch.no_grad()
def compare(model,base,edited,depth=4):
    vals=[]
    for rows in (base,edited):
        a,x,m,_=tensors(rows)
        vals.append(model(a,x,m,depth).numpy())
    d=Counter(n=len(base))
    dev=0.
    for a,b,ex in zip(*vals,base,strict=True):
        seq=ex[4]
        n=len(seq)
        qa=np.argsort(a[:n],kind="stable").tolist()
        qb=np.argsort(b[:n],kind="stable").tolist()
        d["base_exact"]+=int(qa==seq)
        d["edited_exact"]+=int(qb==seq)
        d["pair_exact"]+=int(qa==qb==seq)
        d["pair_agree"]+=int(qa==qb)
        dev+=float(np.abs(a[:n]-b[:n]).mean())
    return {**d,"mean_score_shift":dev/len(base)}


def run(out,ck):
    start=time.process_time()
    torch.set_num_threads(1)
    base=graphs(190076,504,(3,5),(0,.08,.18))
    changed=inflate(base,50421,.47)
    panel={}
    for n,s in ((7,98813),(9,98153)):
        x=graphs(s,200,(n,),(0,.1))
        panel[f"n{n}_moderate"]=x,inflate(x,s+17,.35)
        panel[f"n{n}_dense"]=x,inflate(x,s+19,.72)
    stats={}
    weights={}
    for seed in (7,23,41):
        for name,coef in (("supervised",0.),("paired",.6)):
            m,wall=train(base,changed,seed,coef)
            key=f"s{seed}_{name}"
            stats[key]={"train_wall_s":wall}
            weights.update({key+"_"+n:w.detach().numpy().copy() for n,w in m.state_dict().items()})
    np.savez_compressed(ck,**weights)
    with np.load(ck,allow_pickle=False) as f:
        for key,r in stats.items():
            net=Rank()
            net.load_state_dict({n:torch.from_numpy(f[key+"_"+n]) for n in net.state_dict()})
            net.eval()
            r["panels"]={n:compare(net,*p) for n,p in panel.items()}
    out.write_text(json.dumps({"runs":stats,"train_pairs":len(base),"cpu_s":time.process_time()-start,
        "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
