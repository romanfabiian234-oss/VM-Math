"""Test adaptive recurrent graph ranking with an exact certificate and fallback."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from graph_rank import Rank,graphs,tensors


def correct_shape(candidate,n):
    return len(candidate)==n and set(candidate)==set(range(n))


def valid(candidate,neighbors,n):
    if not correct_shape(candidate,n):
        return False
    pos={node:i for i,node in enumerate(candidate)}
    return all(pos[u]<pos[v] for u,v in neighbors)


def kahn(neighbors,n):
    req=[0]*n
    for u,v in neighbors:req[v]|=1<<u
    used=0
    out=[]
    for _ in range(n):
        cand=[i for i,d in enumerate(req) if not used&(1<<i) and d&~used==0]
        if len(cand)!=1:
            return None
        i=cand[0]
        used|=1<<i
        out.append(i)
    return out


def pre(state):
    a,x,m=state
    fw=a/a.sum(-1,keepdim=True).clamp_min(1)
    bw=a.transpose(-1,-2)
    bw=bw/bw.sum(-1,keepdim=True).clamp_min(1)
    return fw,bw


def tick(model,h,x,m,fw,bw):
    z=torch.tanh(model.cell(torch.cat((h,bw@h,fw@h,x),-1)))
    return (.35*h+.65*z)*m.unsqueeze(-1)


@torch.no_grad()
def adaptive(model,rows,neighbors):
    a,x,m,_=tensors(rows)
    fw,bw=pre((a,x,m))
    h=torch.tanh(model.start(x))*m.unsqueeze(-1)
    todo=list(range(len(rows)))
    pred=[None]*len(rows)
    depth_count=Counter()
    calls=0
    n=[len(s[4]) for s in rows]
    for step in range(1,9):
        if not todo:break
        h=tick(model,h,x,m,fw,bw)
        calls+=len(todo)
        if step not in (1,4,8):continue
        remaining=[]
        score=model.read(h).squeeze(-1).numpy()
        for j,i in enumerate(todo):
            candidate=np.argsort(score[j,:n[i]],kind="stable").tolist()
            if valid(candidate,neighbors[i],n[i]):
                pred[i]=candidate
                depth_count[step]+=1
            else:
                remaining.append(j)
        h,x,m,fw,bw=h[remaining],x[remaining],m[remaining],fw[remaining],bw[remaining]
        todo=[todo[j] for j in remaining]
    for i in todo:
        pred[i]=kahn(neighbors[i],n[i])
    return pred,{"depth":depth_count,"fallbacks":len(todo),"recurrent_row_calls":calls}


def run(ck,seed):
    t=time.process_time()
    torch.set_num_threads(1)
    model=Rank()
    with np.load(ck,allow_pickle=False) as f:
        model.load_state_dict({k:torch.from_numpy(f[f"s{seed}_d4_"+k]) for k in model.state_dict()})
    model.eval()
    rows=graphs(779321,480,(7,9),(0,.2,.55))
    neighbors=[list(zip(*np.nonzero(r[0]),strict=True)) for r in rows]
    target=[r[4] for r in rows]
    started=time.perf_counter()
    ref=[kahn(es,len(p)) for es,p in zip(neighbors,target,strict=True)]
    fixed_ar=time.perf_counter()-started
    started=time.perf_counter()
    a,x,m,_=tensors(rows)
    with torch.no_grad():score=model(a,x,m,4).numpy()
    pred=[np.argsort(v[:len(p)],kind="stable").tolist() for v,p in zip(score,target,strict=True)]
    fixed_net=time.perf_counter()-started
    started=time.perf_counter()
    hybrid,stats=adaptive(model,rows,neighbors)
    elapsed=time.perf_counter()-started
    return {"total":len(rows),"fallback":stats,
            "right":{"exact":sum(a==b for a,b in zip(ref,target,strict=True)),
            "fixed_four":sum(a==b for a,b in zip(pred,target,strict=True)),
            "adaptive_certified":sum(a==b for a,b in zip(hybrid,target,strict=True))},
            "reference_wall_s":fixed_ar,"fixed_four_wall_s":fixed_net,"adaptive_wall_s":elapsed,
            "cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({str(seed):run(a.checkpoint,seed) for seed in (7,23,41)},sort_keys=True,indent=2)+"\n")
