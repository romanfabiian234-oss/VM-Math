"""Adapt a learned math planner to attend to the final question phrase."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from learned_trace_planner import choice,loss
from train_constant_planner import COUNT,ConstantFactor,batch,prepare,measure
from train_factor_planner import encode_packed


class GoalFocus(ConstantFactor):
    def __init__(self,vocab,focus=True):
        super().__init__(len(vocab),True)
        self.focus=focus
        self.dot=vocab.index(".")
        self.query=vocab.index("?")
        self.digit=tuple(i for i,w in enumerate(vocab) if len(w)==1 and w.isascii() and w.isdigit())
        self.summary=nn.Linear(96,1)
        self.adapter=nn.Linear(96,96,bias=False)
        self.op_bias=nn.Linear(96,5,bias=False)
        nn.init.zeros_(self.adapter.weight)
        nn.init.zeros_(self.op_bias.weight)

    def scope(self,tok):
        visible=tok!=0
        if not self.focus:
            return visible
        digits=torch.isin(tok,torch.tensor(self.digit))
        period=(tok==self.dot)&~(F.pad(digits[:,:-1],(1,0))&F.pad(digits[:,1:],(0,1)))
        question=(tok==self.query)
        cols=torch.arange(tok.shape[1])[None,:].expand_as(tok)
        target=(cols*question).amax(-1,keepdim=True)
        start=(cols*(period&(cols<target))).amax(-1,keepdim=True)
        segment=(cols>start)&(cols<=target)&visible
        return torch.where((target>start+1).expand_as(segment),segment,visible)

    def forward(self,tok,positions,valid,steps):
        b=torch.arange(len(tok))[:,None]
        flags=torch.zeros_like(tok)
        flags[b.expand_as(positions)[valid],positions[valid]]=1
        states,res=encode_packed(self.enc,self.emb(tok)+flags[:,:,None]*self.anchor,tok)
        scope=self.scope(tok)
        priority=self.summary(states).squeeze(-1).masked_fill(~scope,-1e4).softmax(-1)
        focus=torch.einsum("bk,bkd->bd",priority,states)
        actual=states[b,positions]
        bank=torch.cat((actual,self.constants.weight[None].expand(len(tok),-1,-1)),1)
        valid=F.pad(valid,(0,COUNT),value=True)
        h=self.initial(res)+self.adapter(focus)
        bias=self.op_bias(focus)
        outs=[]
        for j in range(steps):
            a=self.op(h)+bias
            o=choice(a)
            hint=self.op_code(o)
            k=self.key(self.before(bank))
            q=(torch.einsum("bd,bkd->bk",self.left(torch.cat((h,hint),-1)),k)/9.8).masked_fill(~valid,-1e4)
            lv=torch.einsum("bk,bkd->bd",choice(q),bank)
            s=(torch.einsum("bd,bkd->bk",self.right(torch.cat((h,hint,lv),-1)),k)/9.8).masked_fill(~valid,-1e4)
            rv=torch.einsum("bk,bkd->bd",choice(s),bank)
            vec=self.mix(torch.cat((lv,rv,o),-1))
            h=self.update(vec,h)
            bank=torch.cat((bank,vec[:,None]),1)
            valid=F.pad(valid,(0,1),value=True)
            outs.append((a,F.pad(q,(0,steps-j),value=-1e4),F.pad(s,(0,steps-j),value=-1e4)))
        return tuple(torch.stack(x,1) for x in zip(*outs))


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    v,constants,panels=prepare(a.data)
    mode=a.focus
    arm="enhanced"
    net=GoalFocus(v,mode=="question")
    with np.load(a.base,allow_pickle=False) as z:
        if z["vocab"].tolist()!=v:
            raise ValueError("source tokenizer changed")
        old={k:torch.from_numpy(z[k].copy()) for k in z.files if k not in ("vocab","metadata")}
        b=net.load_state_dict(old,strict=False)
        if set(b.missing_keys)!={"summary.weight","summary.bias","adapter.weight","op_bias.weight"} or b.unexpected_keys:
            raise ValueError("unexpected base checkpoint layout")
    p=a.out
    p.mkdir(parents=True,exist_ok=True)
    if (p/"resume.pt").exists():
        raise FileExistsError(p)
    opt=torch.optim.AdamW(net.parameters(),lr=.00045)
    data=panels["enhanced"]["train"]
    wall,cpu=time.perf_counter(),time.process_time()
    log=[]
    contract=dict(arm=arm,goal_focus=mode,constants=[str(x) for x in constants],
                  seed=a.seed,width=96,batch=a.batch,version=1,base_sha=sha256(a.base.read_bytes()).hexdigest())
    for j in range(1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([712547,a.seed,j]))
        x,p0,m,o,l,r=batch(data,rng.integers(0,len(data),a.batch))
        z=loss(*net(x,p0,m,o.shape[1]),o,l,r)
        opt.zero_grad(set_to_none=True)
        z.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            log.append([j,float(z.detach())])
            save(p/"resume.pt",dict(model=net.state_dict(),optimizer=opt.state_dict(),step=j,
                                    contract=contract,history=log))
            print(json.dumps(dict(step=j,loss=log[-1][1],focus=mode)),flush=True)
    spent=time.perf_counter()-wall
    ct=time.process_time()-cpu
    result={a:measure(net,panels[a]["held"]) for a in ("literal","enhanced","word")}
    w=p/"weights.npz"
    np.savez_compressed(w,**{k:t.detach().numpy() for k,t in net.state_dict().items()},
                        vocab=np.asarray(v),metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    out=dict(**contract,steps=a.steps,holdout=result,parameters=sum(t.numel() for t in net.parameters()),
             wall_seconds=spent,cpu_seconds=ct,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             weights_sha256=sha256(w.read_bytes()).hexdigest(),history=log)
    (p/"result.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--focus",choices=("question","all"),required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path("checkpoints/neural-constants-enhanced37.npz"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--seed",type=int,default=37)
    a=p.parse_args()
    if not 1<=a.steps<=8000 or not 1<=a.threads<=6 or not 8<=a.batch<=96:
        p.error("invalid local CPU budget")
    print(json.dumps(run(a),indent=2))
