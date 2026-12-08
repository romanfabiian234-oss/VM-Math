"""Controlled retraining after a causal-prefix audit of a text-to-action network."""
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
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

from learned_arithmetic_chain import save
from learned_trace_planner import Planner,batch,choice,loss,measure,split
from neural_contrast_corpus import pairs,reorder


def encode_packed(encoder,emb,tok):
    m=(tok!=0)
    lengths=m.sum(1).cpu()
    seq=pack_padded_sequence(emb,lengths,batch_first=True,enforce_sorted=False)
    encoded,_=encoder(seq)
    states,_=pad_packed_sequence(encoded,batch_first=True,total_length=tok.shape[1])
    pool=(states*m.unsqueeze(-1)).sum(1)/lengths[:,None].to(states.dtype)
    return states,pool


class Packed(Planner):
    """Original heads: fix an issue in which neighbours' padding changes a prediction."""
    def forward(self,tok,positions,valid,steps):
        states,context=encode_packed(self.enc,self.emb(tok),tok)
        bank=states[torch.arange(len(tok))[:,None],positions]
        h=self.initial(context)
        outs=[]
        for j in range(steps):
            a=self.op(h)
            q=torch.einsum("bd,bkd->bk",self.left(h),bank).masked_fill(~valid,-1e4)
            s=torch.einsum("bd,bkd->bk",self.right(h),bank).masked_fill(~valid,-1e4)
            lv=torch.einsum("bk,bkd->bd",choice(q),bank)
            rv=torch.einsum("bk,bkd->bd",choice(s),bank)
            vec=self.mix(torch.cat((lv,rv,choice(a)),-1))
            h=self.update(vec,h)
            bank=torch.cat((bank,vec[:,None]),1)
            valid=F.pad(valid,(0,1),value=True)
            outs.append((a,F.pad(q,(0,steps-j),value=-1e4),F.pad(s,(0,steps-j),value=-1e4)))
        return tuple(torch.stack(x,1) for x in zip(*outs))


class Factor(Planner):
    """Explicit span marker + operation-conditioned and sequential pointers."""
    def __init__(self,v,d=96):
        super().__init__(v,d)
        self.anchor=nn.Parameter(torch.zeros(d))
        self.op_code=nn.Linear(5,24)
        self.before=nn.LayerNorm(d)
        self.left=nn.Sequential(nn.Linear(d+24,d),nn.GELU(),nn.Linear(d,d))
        self.right=nn.Sequential(nn.Linear(2*d+24,d),nn.GELU(),nn.Linear(d,d))
        self.key=nn.Linear(d,d,bias=False)

    def forward(self,tok,positions,valid,steps):
        b=torch.arange(len(tok))[:,None]
        yes=b.expand_as(positions)[valid]
        flags=torch.zeros_like(tok)
        flags[yes,positions[valid]]=1
        states,res=encode_packed(self.enc,self.emb(tok)+flags[:,:,None]*self.anchor,tok)
        bank=states[b,positions]
        h=self.initial(res)
        outs=[]
        for j in range(steps):
            a=self.op(h)
            o=choice(a)
            hint=self.op_code(o)
            norm=self.before(bank)
            k=self.key(norm)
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


def padding_control(net,panel):
    from learned_trace_planner import batch as build
    net.eval()
    identical=0
    with torch.no_grad():
        for j in range(60):
            a=[j,(j+79)%len(panel)]
            z=build(panel,a)
            w=build(panel,[j])
            common=net(*z[:3],z[3].shape[1])
            single=net(*w[:3],w[3].shape[1])
            n=w[3].shape[1]
            # Compare predicted choices when an unrelated row changes padding.
            identical+=all(torch.equal(x[0,:n].argmax(-1),y[0].argmax(-1)) for x,y in zip(common,single))
    return identical


@torch.no_grad()
def measure_pairs(net,data):
    net.eval()
    rows=[r for pair in data for r in pair]
    predicted=[]
    for start in range(0,len(rows),64):
        sub=rows[start:start+64]
        tok,idx,vis,*_=batch(sub,np.arange(len(sub)))
        o,l,r=(x.argmax(-1) for x in net(tok,idx,vis,4))
        for i,(_,_,trace) in enumerate(sub):
            def matches(t):
                if int(o[i,len(t)])!=4:
                    return False
                for j,(op,u,v) in enumerate(t):
                    x,y=int(l[i,j]),int(r[i,j])
                    if int(o[i,j])!=op or not ((x in u and y in v)
                         or (op in (0,2) and x in v and y in u)):
                        return False
                return True
            predicted.append(matches(trace) or matches(reorder(trace)))
    return dict(rows=len(rows),pairs=len(data),full=sum(predicted),
                both=sum(a and b for a,b in zip(predicted[::2],predicted[1::2])))


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    v,rows,groups=split(a.data)
    train=rows["train"]
    contrast,test_info=pairs(v,240,False,605733)
    extra,train_info=pairs(v,1800,True,4017) if a.mix else ([],{})
    synthetic=[case for pair in extra for case in pair]
    training=train+synthetic
    net={"packed":Packed,"factor":Factor}[a.arm](len(v))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    step=0
    history=[]
    contract=dict(version=1,arm=a.arm,seed=a.seed,batch=a.batch)
    if a.mix:
        contract["mix"]=a.mix
    if a.resume:
        obj=torch.load(root/"resume.pt",weights_only=True,map_location="cpu")
        if obj["contract"]!=contract or obj["step"]>=a.steps:
            raise ValueError("invalid checkpoint target")
        step,history=obj["step"],obj["history"]
        net.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
    elif (root/"resume.pt").exists():
        raise FileExistsError(root)
    wall,cpu=time.perf_counter(),time.process_time()
    for k in range(step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,k,44189]))
        ids=rng.integers(0,len(train),a.batch)
        if a.mix:
            sel=(np.arange(a.batch)+k)%4==0
            ids[sel]=len(train)+rng.integers(0,len(synthetic),int(sel.sum()))
        tok,b,valid,o,l,r=batch(training,ids)
        z=loss(*net(tok,b,valid,o.shape[1]),o,l,r)
        opt.zero_grad(set_to_none=True)
        z.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if k%100==0 or k==a.steps:
            history.append([k,float(z.detach())])
            save(root/"resume.pt",dict(model=net.state_dict(),optimizer=opt.state_dict(),
                                      contract=contract,step=k,history=history))
            print(json.dumps({"step":k,"loss":history[-1][1],"arm":a.arm}),flush=True)
    elapsed,spent=time.perf_counter()-wall,time.process_time()-cpu
    weights=root/"weights.npz"
    np.savez_compressed(weights,**{k:t.detach().numpy() for k,t in net.state_dict().items()},
                       vocab=np.asarray(v),metadata=np.asarray(json.dumps(contract)))
    hold=rows["structural_holdout"]
    res=dict(**contract,steps=a.steps,parameters=sum(p.numel() for p in net.parameters()),
             structural_groups=groups,holdout=measure(net,hold),train_probe=measure(net,train[:320]),
             padding_choice_invariant=padding_control(net,hold),padding_cases=60,history=history,
             contrast_holdout=measure_pairs(net,contrast),contrast_train= dict(train_info),contrast_families=dict(test_info),
             wall_seconds=elapsed,cpu_seconds=spent,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    (root/"result.json").write_text(json.dumps(res,indent=2)+"\n")
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("packed","factor"),required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--mix",type=int,choices=(0,25),default=0)
    a=p.parse_args()
    if not 1<=a.threads<=6 or not 8<=a.batch<=96 or not 1<=a.steps<=16000:
        p.error("invalid local CPU budget")
    print(json.dumps(run(a),indent=2))
