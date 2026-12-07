"""Learn a recurrent graph ranking function and test longer unseen chains."""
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


def graphs(seed,size,widths,extra_choices,padded=MAX):
    r=random.Random(seed)
    samples=[]
    for i in range(size):
        n=widths[i%len(widths)]
        seq=r.sample(range(n),n)
        extra=extra_choices[i%len(extra_choices)]
        a=np.zeros((padded,padded),np.float32)
        for j,u in enumerate(seq):
            for k in range(j+1,n):
                if k==j+1 or r.random()<extra:
                    a[u,seq[k]]=1
        ins,outs=a.sum(0),a.sum(1)
        mask=np.arange(padded)<n
        x=np.stack([ins/(n-1),outs/(n-1),(ins==0)*mask,(outs==0)*mask,mask*(n/MAX),mask],axis=-1).astype(np.float32)
        target=np.zeros(padded,np.float32)
        target[seq]=np.arange(n)/(n-1)
        samples.append((a,x,mask,target,seq))
    return samples


def tensors(samples):
    return [torch.from_numpy(np.stack(x)) for x in zip(*(s[:4] for s in samples),strict=True)]


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Linear(6,12)
        self.cell=nn.Linear(42,12)
        self.read=nn.Linear(12,1)

    def forward(self,a,x,mask,depth):
        m=mask.unsqueeze(-1)
        h=torch.tanh(self.start(x))*m
        fw=a/a.sum(-1,keepdim=True).clamp_min(1)
        bw=a.transpose(-1,-2)
        bw=bw/bw.sum(-1,keepdim=True).clamp_min(1)
        for _ in range(depth):
            z=torch.tanh(self.cell(torch.cat((h,bw@h,fw@h,x),-1)))
            h=(.35*h+.65*z)*m
        return self.read(h).squeeze(-1)


def train(data,seed,depth,factory=Rank):
    torch.manual_seed(seed)
    a,x,m,y=tensors(data)
    model=factory()
    opt=torch.optim.AdamW(model.parameters(),lr=.012)
    t=time.perf_counter()
    for _ in range(40):
        for ids in torch.randperm(len(a)).split(84):
            u=model(a[ids],x[ids],m[ids],depth)
            loss=nn.functional.smooth_l1_loss(u[m[ids]],y[ids][m[ids]])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model,time.perf_counter()-t


@torch.no_grad()
def measure(model,depth,samples):
    a,x,m,y=tensors(samples)
    c=Counter(n=len(samples))
    preds=(model(a,x,m,depth).numpy() if model is not None else (x[:,:,0]-x[:,:,1]).numpy())
    for expr,ys,sample in zip(a.numpy(),preds,samples,strict=True):
        true=sample[4]
        n=len(true)
        guess=np.argsort(ys[:n],kind="stable").tolist()
        c["exact"]+=int(guess==true)
        rank={j:i for i,j in enumerate(guess)}
        predicted_edges=[rank[u]<rank[v] for u,v in zip(*np.nonzero(expr),strict=True)]
        c["valid_all_edges"]+=int(all(predicted_edges))
        c["edges"]+=len(predicted_edges)
        c["edges_ok"]+=sum(predicted_edges)
    return c


def run(out,ck):
    start=time.process_time()
    torch.set_num_threads(1)
    train_data=graphs(1241,504,(3,5),(0,.3,.55))
    panels={"familiar":graphs(2522,160,(3,5),(0,.3,.55)),
        "seven_chain":graphs(4935,160,(7,),(0,)),
        "seven_shortcuts":graphs(3224,160,(7,),(.25,.6)),
        "nine_chain":graphs(39125,160,(9,),(0,)),
        "nine_shortcuts":graphs(19826,160,(9,),(.25,.6))}
    outcomes={}
    weights={}
    for seed in (7,23,41):
        for depth in (1,4):
            model,wall=train(train_data,seed,depth)
            prefix=f"s{seed}_d{depth}"
            weights.update({prefix+"_"+k:v.detach().numpy().copy() for k,v in model.state_dict().items()})
            outcomes[prefix]={"train_wall_s":wall,"estimated_recurrent_calls_per_row":40*depth}
    np.savez_compressed(ck,**weights)
    with np.load(ck,allow_pickle=False) as z:
        for key,stats in outcomes.items():
            model=Rank()
            model.load_state_dict({k:torch.from_numpy(z[key+"_"+k]) for k in model.state_dict()})
            model.eval()
            d=int(key[-1])
            stats["eval"]={str(dep):{k:measure(model,dep,p) for k,p in panels.items()}
                           for dep in ((1,) if d==1 else (2,4,6,8))}
    out.write_text(json.dumps({"runs":outcomes,"degree_control":{k:measure(None,0,p) for k,p in panels.items()},
        "parameters":sum(v.numel() for v in model.parameters()),"train_size":len(train_data),
        "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
