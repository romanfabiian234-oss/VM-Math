"""Frozen readout probe: commutative addition versus ordered subtraction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from portable_optimizer import public_model
from train_fraction_candidate_ranker import NO,PROGRAMS,Rank,batch,hold,seal


@torch.inference_mode()
def evaluate(model,rows):
    x,p,n,y=batch(rows)
    z=model(x,p,n)
    h,_=model.reader(model.emb(x));i=torch.arange(len(x))
    q=h[i,n-1];slots=h[i[:,None],p]
    l,r=slots[:,model.left],slots[:,model.right]
    cs=q[:,None,:].expand(-1,len(PROGRAMS),-1)
    op=model.op(model.ops)[None].expand(len(x),-1,-1)
    reverse=model.score(torch.cat((r,l,cs,op),dim=-1)).squeeze(-1)
    changed=z.clone()
    changed[:,:3]=(changed[:,:3]+reverse[:,:3])*.5
    ref=torch.tensor([q for q in range(len(PROGRAMS)) if PROGRAMS[q][0]=="ADD"])
    norm=torch.isin(y,ref)
    sub=~norm&y.ne(NO);reject=y.eq(NO)
    out={}
    for name,a in (("standard",z),("permutation_average",changed)):
        v=a.argmax(1);ok=v.eq(y)
        out[name]=dict(full=int(ok.sum()),add=int((ok&norm).sum()),sub=int((ok&sub).sum()),reject=int((ok&reject).sum()))
    out["counts"]=dict(add=int(norm.sum()),sub=int(sub.sum()),reject=int(reject.sum()))
    out["seal"]=seal(rows)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    data=hold();out={}
    for w in a.paths:
        state,info=public_model(w);m=Rank().eval();m.load_state_dict(state)
        out[f'{info["seed"]}-{info["arm"]}']=dict(
            router_sha256=sha256(w.read_bytes()).hexdigest(),
            panels={k:evaluate(m,v) for k,v in data.items()})
    print(json.dumps(out,indent=2,allow_nan=False))
