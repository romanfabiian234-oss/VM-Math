"""Matched collision-aware training with optional query-position labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_table_comparison_factor import Compare, FIT, HOLD, N, assemble, draw

STEPS=1200
ARMS=("cell","position")


def related(raw, variants):
    r,c,x,p,ds,o=raw
    cols=c.copy()
    for i, v in enumerate(variants):
        l,h,j=p[i]
        if v in ("left","right"):
            cols[i,j]=r[i,l if v=="left" else h]
        elif v=="double":
            cols[i,j]=r[i,l]
            cols[i,(j+1)%c.shape[1]]=r[i,h]
        elif v=="irrelevant":
            third=next(k for k in range(len(r[i])) if k not in (l,h))
            cols[i,(j+1)%c.shape[1]]=r[i,third]
        elif v!="clean":
            raise ValueError(v)
    return r,cols,x,p,ds,o


class Locate(Compare):
    def __init__(self):
        super().__init__("factor")

    def pointer(self,r,c,q):
        z=torch.where(q.lt(N)[...,None],self.names(q.clamp_max(N-1)),self.marker((q-N).clamp(0,5)))
        states,h=self.read(z)
        h=h.squeeze(0)
        contexts=(states+self.read(z.flip(1))[0].flip(1))*.5
        queries=[]; axes=[]
        for ids, head in zip((r,r,c),self.roles):
            score=(head(contexts)*z).sum(-1)/40**.5
            valid=ids[:,:,None].eq(q[:,None,:])&q.lt(N)[:,None,:]
            queries.append(score.masked_fill(~q.lt(N),-24))
            axes.append(score[:,None,:].masked_fill(~valid,-24).logsumexp(-1))
        return axes,self.operator(h).flatten(),queries

    def fit_forward(self,r,c,x,q):
        axes,op,qpos=self.pointer(r,c,q)
        l,d,k=(t.softmax(1) for t in axes)
        col=(x*k[:,None,:]).sum(-1)
        a=(col*l).sum(-1); b=(col*d).sum(-1)
        return self.readout(a,b,op),axes,op,qpos


def freeze_panels():
    out={}
    variants=("clean","left","right","double","irrelevant")
    for key,seed,rs,cs,nw,orders in (
        ("fit_style",963300,4,3,False,FIT),
        ("held_wide",963320,16,11,True,HOLD),
        ("held_wide_repeat",963322,16,11,True,HOLD),
    ):
        raw=draw(seed,512,rs,cs,nw,orders)
        positions=role_positions(raw[-1])
        for mode in variants:
            tab=related(raw,[mode]*512)
            ds=(assemble(tab),assemble(tab,flip=True),assemble(tab,swap_q=True),assemble(tab,swap_q=True,flip=True))
            out[f"{key}:{mode}"]=(ds,positions,dict(
                n=512,inputs=sha256(b"".join(x.numpy().tobytes() for d in ds for x in d[:4])).hexdigest(),
                labels=sha256(b"".join(x.numpy().tobytes() for d in ds for x in d[4:])).hexdigest()))
    return out


def role_positions(order):
    return torch.from_numpy(np.argsort(order,axis=1)[:,:3]*2+1)


@torch.inference_mode()
def evaluate(m,sets):
    def all_count(seq):
        return int(torch.stack(seq).all(0).sum())
    result={}
    for key,(ds,expected,digest) in sets.items():
        ok=[];roles=[];dirs=[];positions=[];coll=[];values=[]
        for r,c,x,q,y,p,op in ds:
            axis,z,qpos=m.pointer(r,c,q)
            ix=torch.stack([v.argmax(1) for v in axis],1)
            i=torch.arange(len(ix))
            a=x[i,ix[:,0],ix[:,2]];b=x[i,ix[:,1],ix[:,2]]
            s=m.readout(a.double(),b.double(),z.double()).gt(0)
            roles.append(ix.eq(p).all(1)); dirs.append(z.gt(0).eq(op.bool()))
            positions.append(torch.stack([a.argmax(1) for a in qpos],1).eq(expected).all(1))
            coll.append(ix[:,0].eq(ix[:,1]))
            ok.append(s.eq(y))
            values.append((a==x[i,p[:,0],p[:,2]])&(b==x[i,p[:,1],p[:,2]]))
        result[key]=dict(seal=digest,right=all_count(ok),roles=all_count(roles),direction=all_count(dirs),
                         correct_positions=all_count(positions),correct_numeric_values=all_count(values),
                         any_same_row_predictions=int(torch.stack(coll).any(0).sum()))
    return result


def verify(m,sets):
    # Only convert the comparison head; encoder, pointer and learned operator stay FP32.
    m.vote.double()
    try:
        return evaluate(m,sets)
    finally:
        m.vote.float()


def run(cfg):
    torch.set_num_threads(cfg.threads);torch.set_num_interop_threads(1);torch.manual_seed(cfg.seed)
    t,cpu=perf_counter(),process_time()
    m=Locate()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    contract=dict(version=1,seed=cfg.seed,arm=cfg.arm,steps=STEPS,params=sum(x.numel() for x in m.parameters()),
                  initial_tensor_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    cfg.out.mkdir(parents=True,exist_ok=True)
    if cfg.no_collisions:contract["training_tables"]="distinct_only"
    cp=cfg.out/"resume.pt"; initial=0; history=[]
    if cfg.resume:
        chk=torch.load(cp,weights_only=True,map_location="cpu")
        if chk["contract"]!=contract or not 1<=chk["step"]<=STEPS:raise ValueError("changed experiment")
        m.load_state_dict(chk["model"]);opt.load_state_dict(chk["optimizer"]);initial=chk["step"];history=chk["history"]
    elif cp.exists():
        raise FileExistsError(cp)
    for step in range(initial+1,STEPS+1):
        seed=np.random.SeedSequence([963151,cfg.seed,step])
        table_seed, mode_seed=seed.spawn(2)
        raw=draw(table_seed,64,4,3,False,FIT)
        mix=np.random.default_rng(mode_seed).permutation(np.repeat(["clean","left","right","irrelevant"],16))
        dat=raw if cfg.no_collisions else related(raw,mix)
        r,c,x,q,y,p,dirs=assemble(dat)
        pos=role_positions(raw[-1])
        z,axis,op,qpos=m.fit_forward(r,c,x,q)
        position=sum(F.cross_entropy(v,pos[:,j]) for j,v in enumerate(qpos))/3
        loc=sum(F.cross_entropy(v,p[:,j]) for j,v in enumerate(axis))/3
        loss=F.binary_cross_entropy_with_logits(z,y.float()) + .30*loc + .30*F.binary_cross_entropy_with_logits(op,dirs.float()) + (.35 if cfg.arm=="position" else 0.)*position
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%120==0:
            history.append(dict(step=step,train_loss=float(loss.detach()),train_roles=float(loc.detach()),train_positions=float(position.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=contract,history=history))
    sets=freeze_panels()
    result=verify(m.eval(),sets)
    path=cfg.out/"weights.npz";tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(path)
    out=dict(config=contract,results=result,history=history,weights_sha256=sha256(path.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)
    tmp=cfg.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(cfg.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--no-collisions",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:v[-1] for k,v in freeze_panels().items()},indent=2))
    elif None in (a.arm,a.seed,a.out):p.error("fit requires arm, seed, and out")
    else:run(a)
