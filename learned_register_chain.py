"""Learn binding of names to mutable neural arithmetic registers."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import P,SHIFT,VOCAB
from learned_digit_chain import DigitNet,BLIND,hard


def name_pool():
    ids=np.array([(a,b,c) for a in range(8) for b in range(8) for c in range(8)],np.int64)
    hold=((ids[:,0]+2*ids[:,1]+3*ids[:,2])%7)==5
    return ids[~hold],ids[hold]


def names(r,n,regs,hidden):
    a,b=name_pool()
    p=b if hidden else a
    ids=r.random((n,len(p))).argpartition(regs,axis=1)[:,:regs]
    return p[ids]


def read_story(r,n,regs,length,width,mode):
    hidden=mode in ("unseen_names","combined")
    query_bank=names(r,n,regs,hidden)
    select=r.integers(0,regs,(n,length))
    target=r.integers(0,regs,n)
    # A name mention is a three-character ID; not a true actor index
    # or a precomputed match. Slot layout is randomized every example.
    mention=query_bank[np.arange(n)[:,None],select]
    query=query_bank[np.arange(n),target]
    initial=r.integers(0,10,(n,regs,width))
    ops=r.integers(0,4,(n,length))
    operand=r.integers(0,10,(n,length,width))
    operand[:,:,1:]=np.where(ops[:,:,None]==3,0,operand[:,:,1:])
    words=np.zeros((n,length,6),np.int64)
    by=r.integers(0,2,(n,length))
    for k in range(4):
        forms=(BLIND[k],)*2 if mode=="combined" else (SHIFT[k],)*2 if mode=="unseen_word_order" else P[k]
        for m,phrase in enumerate(forms):
            idx=(ops==k)&(by==m)
            words[idx,:len(phrase)]=[1 if w=="@" else VOCAB[w] for w in phrase]
    # Independent integer oracle for the opened benchmark only.
    powers=10**np.arange(width,dtype=np.int64)
    states=initial@powers
    trace=[]
    for j in range(length):
        a=states[np.arange(n),select[:,j]]
        v=operand[:,j]@powers
        op=ops[:,j]
        z=np.select((op==0,op==1,op==2),(a+v,a-v,v-a),a*v)%10**width
        states[np.arange(n),select[:,j]]=z
        trace.append(z)
    expected=states[np.arange(n),target]
    return tuple(torch.from_numpy(x) for x in (
        query_bank,mention,query,initial,operand,words,select,target,np.stack(trace,1),expected))


class Address(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=="cat":
            self.score=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,1))
        else:
            self.key=nn.Linear(24,32,bias=False)
            self.ask=nn.Linear(24,32,bias=False)

    def forward(self, slots, needed):
        slots=F.one_hot(slots,8).flatten(-2).float()
        needed=F.one_hot(needed,8).flatten(-2).float()
        if self.mode=="factor":
            return torch.einsum("bik,bjk->bij",self.ask(needed),self.key(slots))
        n,m=needed.shape[1],slots.shape[1]
        return self.score(torch.cat((needed[:,:,None].expand(-1,-1,m,-1),
                                    slots[:,None].expand(-1,n,-1,-1)),-1)).squeeze(-1)


def load_frozen(path):
    with np.load(path,allow_pickle=False) as f:
        z=json.loads(str(f["metadata"]))
        if z.get("lexical")!="pairs":
            raise ValueError("need pair-filter weights")
        net=DigitNet(z["width"],"pairs")
        net.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files if k!="metadata"},strict=True)
    net.eval()
    return net


@torch.no_grad()
def evaluate(router,arith):
    metrics={}
    for j,(mode,regs,length,width) in enumerate((
            ("same",3,4,3),("unseen_names",3,4,3),("unseen_slots",5,4,3),
            ("longer",5,9,6),("unseen_word_order",3,4,3),("combined",5,9,6))):
        d=read_story(np.random.default_rng(760179+j),640,regs,length,width,mode)
        m=dict(total=640,final=0,trace=0,all_bindings=0,address_events=0)
        for b in zip(*(x.split(64) for x in d),strict=True):
            n,mention,query,initial,operand,text,select,want,trace,expected=b
            state=F.one_hot(initial,10).float()
            address=router(n,torch.cat((mention,query[:,None]),1)).argmax(-1)
            row=torch.arange(len(n))
            points=[]
            powers=10**torch.arange(width)
            for s in range(length):
                loc=address[:,s]
                digits=state[row,loc].argmax(-1)
                prediction,_,_=arith(digits,operand[:,s:s+1],text[:,s:s+1])
                after=prediction[:,0].argmax(-1)
                state[row,loc]=F.one_hot(after,10).float()
                points.append(after@powers)
            output=state[row,address[:,-1]].argmax(-1)@powers
            m["final"]+=int((output==expected).sum())
            m["trace"]+=int((torch.stack(points,1)==trace).all(-1).sum())
            m["all_bindings"]+=int((address==torch.cat((select,want[:,None]),1)).all(-1).sum())
            m["address_events"]+=int((address[:,:-1]==select).sum())
        metrics[mode]=m
    return metrics


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    model=Address(a.mode)
    target=a.out
    target.mkdir(parents=True,exist_ok=True)
    if (target/"weights.npz").exists():
        raise FileExistsError(target)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    tic,cpu=time.perf_counter(),time.process_time()
    history=[]
    for j in range(1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([127634,a.seed,j]))
        n=names(rng,a.batch,int(rng.integers(2,4)),False)
        selections=rng.integers(0,n.shape[1],(a.batch,6))
        want=n[np.arange(a.batch)[:,None],selections]
        z=model(torch.from_numpy(n),torch.from_numpy(want))
        loss=F.cross_entropy(z.flatten(0,1),torch.from_numpy(selections).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j%300==0 or j==a.steps:
            history.append([j,float(loss.detach())])
            print(json.dumps({"step":j,"loss":history[-1][1],"mode":a.mode}),flush=True)
    info=dict(width=3,alphabet=8,mode=a.mode,seed=a.seed,steps=a.steps)
    output=target/"weights.npz"
    np.savez_compressed(output,**{k:v.detach().numpy() for k,v in model.state_dict().items()},
                       metadata=np.asarray(json.dumps(info,sort_keys=True)))
    result=dict(**info,parameters=sum(x.numel() for x in model.parameters()),
                arithmetic_sha256=hashlib.sha256(a.arithmetic.read_bytes()).hexdigest(),
                weights_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                train_wall_seconds=time.perf_counter()-tic,train_cpu_seconds=time.process_time()-cpu,
                holdout=evaluate(model,load_frozen(a.arithmetic)),history=history)
    result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    (target/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("cat","factor"),required=True)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=16000)
    p.add_argument("--batch",type=int,default=160)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if not (1<=a.steps<=45000 and 1<=a.threads<=6 and 16<=a.batch<=384):
        p.error("bounded CPU training parameters")
    print(json.dumps(fit(a),indent=2))
