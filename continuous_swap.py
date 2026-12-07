"""Compare latent affine and nonlinear update on numeric values outside train."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

from latent_swap import VALUES,episodes


def panel(seed,count,width,length,lo,hi,divisor=1):
    key,addr,mask,active,goal=episodes(seed,count,width,length)
    r=np.random.default_rng(seed+1293)
    values=torch.from_numpy((r.integers(lo,hi+1,(count,VALUES+1)).astype(np.float32))/divisor)
    h=torch.gather(values,1,key)
    y=torch.gather(values,1,goal)
    ok=key!=VALUES
    return h,addr,mask,ok,y


class Update(nn.Module):
    def __init__(self,nonlinear):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1)) if nonlinear else nn.Linear(2,1)

    def forward(self,initial,addr,touch,project=False):
        h=initial
        for i in range(addr.shape[1]):
            other=torch.gather(h,1,addr[:,i])
            p=self.net(torch.stack((h,other),-1)).squeeze(-1)
            if project:p=p.round()
            h=torch.where(touch[:,i],p,h)
        return h


def fit(data,seed,nonlinear):
    torch.manual_seed(seed)
    m=Update(nonlinear)
    o=torch.optim.AdamW(m.parameters(),lr=.027,weight_decay=0)
    t=time.perf_counter()
    for _ in range(46):
        for i in torch.randperm(len(data[0])).split(84):
            a,b,c,d,y=(z[i] for z in data)
            p=m(a,b,c)
            loss=(p[d]-y[d]).square().mean()
            o.zero_grad();loss.backward();o.step()
    return m,time.perf_counter()-t


@torch.no_grad()
def score(m,data,project):
    a,b,c,d,y=data
    pred=m(a,b,c,project)
    err=(pred-y).abs()
    flag=(err<=1e-4)|~d
    return {"n":len(y),"value_exact_all":int(flag.all(1).sum()),
            "output_rounding_only_all":int((((pred.round()-y).abs()<=1e-4)|~d).all(1).sum()),
            "mae":float(err[d].mean()),"max_error":float(err[d].max())}


def run(out,ck):
    t=time.process_time()
    torch.set_num_threads(1)
    train=panel(36811,840,(3,5),(1,2,3,4),-3,3)
    panels={"near":panel(843011,180,(7,9),(4,16),-3,3),
            "large_integer":panel(192101,180,(7,9),(16,64),-100,100),
            "new_fractions":panel(891472,180,(7,9),(16,64),-129,137,8)}
    output={}
    weights={}
    for seed in (7,23,41):
        for mode in (False,True):
            m,wall=fit(train,seed,mode)
            name=f"s{seed}_{'tanh' if mode else 'affine'}"
            output[name]={"train_wall_s":wall}
            weights.update({name+"_"+k:x.detach().numpy().copy() for k,x in m.state_dict().items()})
    np.savez_compressed(ck,**weights)
    with np.load(ck,allow_pickle=False) as z:
        for name,r in output.items():
            m=Update(name.endswith("tanh"))
            m.load_state_dict({k:torch.from_numpy(z[name+"_"+k]) for k in m.state_dict()})
            m.eval()
            r["panels"]={k:{"continuous":score(m,x,False),"rounded_per_step":score(m,x,True)}
                         for k,x in panels.items()}
    out.write_text(json.dumps({"results":output,"train_rows":len(train[0]),"cpu_s":time.process_time()-t,
        "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
