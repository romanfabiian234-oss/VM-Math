"""Per-episode value projection and finite-table certification for numeric swaps."""
import argparse
import json
from pathlib import Path
import random
import resource
import time
import numpy as np
import torch

from latent_swap import episodes,VALUES
from continuous_swap import Update


def make(seed,count,width,length,large):
    k,addr,touch,_,end=episodes(seed,count,width,length)
    rng=random.Random(seed)
    v=[]
    for _ in range(count):
        candidates=[i/1024 for i in range(-5,6)]+[float(2**(26 if large else 10)),float(-2**(26 if large else 10))]
        v.append(rng.sample(candidates,len(candidates)))
    v=torch.tensor(v,dtype=torch.float32)
    return torch.gather(v,1,k),addr,touch,k!=VALUES,torch.gather(v,1,end)


def nearest(proposed,initial,valid):
    n=proposed.ndim-1
    shape=(initial.shape[0],*([1]*n),initial.shape[1])
    dist=(proposed.unsqueeze(-1)-initial.reshape(shape)).abs().masked_fill(~valid.reshape(shape),torch.inf)
    flat=dist.argmin(-1).reshape(initial.shape[0],-1)
    return torch.gather(initial,1,flat).reshape(proposed.shape)


@torch.no_grad()
def legal(m,initial,valid):
    q=initial.shape[1]
    own=initial[:,:,None].expand(-1,-1,q)
    peer=initial[:,None,:].expand(-1,q,-1)
    pred=m.net(torch.stack((own,peer),dim=-1)).squeeze(-1)
    hit=nearest(pred,initial,valid)==peer
    relevant=valid[:,:,None]&valid[:,None,:]
    return (hit|~relevant).reshape(len(initial),-1).all(1)


@torch.no_grad()
def verify(m,env):
    x,addr,touch,valid,expected=env
    safe=legal(m,x,valid)
    u=x
    h=x
    exact=x
    for t in range(addr.shape[1]):
        peer=torch.gather(h,1,addr[:,t])
        pred=m.net(torch.stack((h,peer),-1)).squeeze(-1)
        h=torch.where(touch[:,t],nearest(pred,x,valid),h)
        w=torch.gather(u,1,addr[:,t])
        u=torch.where(touch[:,t],m.net(torch.stack((u,w),-1)).squeeze(-1),u)
        exact=torch.gather(exact,1,addr[:,t])
    def right(q):return ((q==expected)|~valid).all(1)
    answer=torch.where(safe[:,None],h,exact)
    return {"rows":len(x),"proved":int(safe.sum()),
            "false_certificate":int((safe&~right(h)).sum()),"ungated_projection_exact":int(right(h).sum()),
            "unprojected_exact":int(right(u).sum()),"proof_or_exact_fallback":int(right(answer).sum()),
            "independent_reference_agrees":int(right(exact).sum())}


def run(path):
    t=time.process_time()
    torch.set_num_threads(1)
    panels={"mixed_range":make(911491,90,(7,9),(74,128),False),
            "extreme_scale_collision":make(547819,90,(7,9),(74,128),True)}
    result={}
    with np.load(path,allow_pickle=False) as z:
        for seed in (7,23,41):
            for mode in ("affine","tanh"):
                key=f"s{seed}_{mode}"
                m=Update(mode=="tanh")
                m.load_state_dict({k:torch.from_numpy(z[key+"_"+k]) for k in m.state_dict()})
                m.eval()
                result[key]={name:verify(m,env) for name,env in panels.items()}
    return {"models":result,"cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
