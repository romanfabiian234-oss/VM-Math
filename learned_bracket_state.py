"""Train a scalar bracket-state update and stress short-to-long generalization."""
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

DELTA=np.array([1,-1,0],dtype=np.int64)


def valid(r,pairs,forced,noise):
    s=[0]*forced
    opened=depth=forced
    while len(s)<2*pairs:
        if opened<pairs and (depth==0 or r.random()<.48):
            s.append(0)
            opened+=1
            depth+=1
        else:
            s.append(1)
            depth-=1
    for _ in range(noise):
        s.insert(r.randrange(len(s)+1),2)
    return np.asarray(s,np.int64)


def panel(seed,n,pairs,forced,noise,mutate=False):
    r=random.Random(seed)
    rows=[]
    for i in range(n):
        a=valid(r,pairs,forced,noise)
        if mutate:
            if i%2==0:a[np.where(a==0)[0][0]]=1
            else:a[np.where(a==1)[0][-1]]=2
        rows.append(a)
    return np.asarray(rows,np.int64)


class State(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw=nn.Parameter(torch.randn(())*.2)
        self.delta=nn.Parameter(torch.randn(3)*.2)

    @property
    def gain(self):
        return .5+.65*torch.sigmoid(self.raw)

    def forward(self,s):
        h=torch.zeros(s.shape[0])
        traces=[]
        a=self.gain
        for column in s.T:
            h=a*h+self.delta[column]
            traces.append(h)
        return torch.stack(traces,dim=1)


def fit(rows,seed):
    torch.manual_seed(seed)
    model=State()
    opt=torch.optim.AdamW(model.parameters(),lr=.05,weight_decay=0)
    x=torch.from_numpy(rows)
    y=torch.from_numpy(np.cumsum(DELTA[rows],axis=1)).float()
    start=time.perf_counter()
    for _ in range(220):
        loss=(model(x)-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.array([float(model.gain.detach()),*model.delta.detach().tolist()]),time.perf_counter()-start


def estimate(seq,weights,feedback):
    a,*d=weights
    h=np.zeros(len(seq),np.float64)
    out=[]
    for tok in seq.T:
        h=a*h+np.asarray(d)[tok]
        pred=np.rint(h).astype(np.int64)
        out.append(pred)
        if feedback:h=pred
    return np.stack(out,axis=1)


def scores(x,guess):
    y=np.cumsum(DELTA[x],axis=1)
    valid_gold=(y.min(1)>=0)&(y[:,-1]==0)
    valid_guess=(guess.min(1)>=0)&(guess[:,-1]==0)
    return {"n":len(x),"all_positions_exact":int((y==guess).all(1).sum()),
            "validity_exact":int((valid_gold==valid_guess).sum()),
            "invalid_accepted":int((~valid_gold&valid_guess).sum()),
            "max_depth_gold":int(y.max()),"max_depth_error":int(np.abs(y-guess).max())}


def run(out,ck):
    start=time.process_time()
    torch.set_num_threads(1)
    train=panel(46151,192,4,2,3)
    datasets={"short":panel(5573,160,4,2,3),"long":panel(9981,240,22,12,20),
              "deep":panel(49811,240,32,21,27),"invalid":panel(81341,240,26,15,13,True)}
    # Flat least-squares control receives current token and time but no state.
    t=np.broadcast_to(np.arange(train.shape[1])[None,:]/10,train.shape)
    def features(s,t):return np.concatenate((np.eye(3)[s],t[...,None]),axis=-1)
    coef=np.linalg.lstsq(features(train,t).reshape(-1,4),np.cumsum(DELTA[train],axis=1).reshape(-1),rcond=None)[0]
    result={"flat":{"panels":{k:scores(x,np.rint(features(x,np.broadcast_to(
        np.arange(x.shape[1])[None,:]/10,x.shape))@coef).astype(np.int64)) for k,x in datasets.items()}}}
    arr={"flat":coef}
    for seed in (7,23,41):
        w,secs=fit(train,seed)
        arr[str(seed)]=w
        result[str(seed)]={"train_wall_s":secs}
    np.savez_compressed(ck,**arr)
    with np.load(ck,allow_pickle=False) as f:
        for seed in (7,23,41):
            w=f[str(seed)]
            result[str(seed)].update({k:{panel_name:scores(x,estimate(x,w,k=="projected")) for panel_name,x in datasets.items()}
                                      for k in ("continuous","projected")})
    out.write_text(json.dumps({"training_rows":len(train),"parameters":["gain","open","close","noop"],
        "runs":result,"cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},
        sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
