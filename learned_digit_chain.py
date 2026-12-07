"""A shared neural digit cell with an optional learned carry scratchpad."""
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

from learned_arithmetic_chain import P,SHIFT,VOCAB,HOLD_PAIR,save
from neural_checkpoint import read as read_portable


BLIND=(("add","to","balance","@"),("take","@","away","from","balance"),
       ("from","@","take","balance","away"),("scale","by","@","balance"))


def digit_data(r,n,length,width,split):
    initial=r.integers(0,10,(n,width))
    operand=r.integers(0,10,(n,length,width))
    op=r.integers(0,4,(n,length))
    if split=="composition":
        j=r.integers(0,length-1,n)
        op[np.arange(n),j]=HOLD_PAIR[0]
        op[np.arange(n),j+1]=HOLD_PAIR[1]
    else:
        for j in range(1,length):
            op[(op[:,j-1]==HOLD_PAIR[0])&(op[:,j]==HOLD_PAIR[1]),j]=0
    # Multiplication uses a one-digit constant. This is part of the data
    # distribution (unlike learned_arithmetic_chain), not a solver in the net.
    operand[:,:,1:]=np.where(op[:,:,None]==3,0,operand[:,:,1:])
    words=np.zeros((n,length,6),np.int64)
    form=r.integers(0,2,(n,length))
    for k in range(4):
        for m,t in enumerate((SHIFT[k],)*2 if split=="word_order" else (BLIND[k],)*2 if split=="word_blind" else P[k]):
            use=(op==k)&(form==m)
            words[use,:len(t)]=[1 if w=="@" else VOCAB[w] for w in t]
    # Spec deliberately independent of label construction below.
    weights=10**np.arange(width,dtype=np.int64)
    invariant=initial@weights
    traces=np.empty_like(operand)
    carries=np.empty_like(operand)
    prev=initial.copy()
    for j in range(length):
        b=operand[:,j]
        operator=op[:,j]
        c=np.zeros(n,np.int64)
        out=[]
        for k in range(width):
            x=prev[:,k]
            y=b[:,k]
            z=np.select([operator==0,operator==1,operator==2],(x+y,x-y,y-x),x*b[:,0])+c
            c=z//10
            out.append(z%10)
            carries[:,j,k]=c+1
        prev=np.stack(out,axis=-1)
        traces[:,j]=prev
        v=b@weights
        invariant=np.select([operator==0,operator==1,operator==2],
                            (invariant+v,invariant-v,v-invariant),invariant*v)%(10**width)
        if not np.array_equal(invariant,prev@weights):
            raise AssertionError("digit labels diverged from integer oracle")
    return tuple(torch.from_numpy(p) for p in (initial,operand,words,op,traces,carries))


def hard(logits):
    p=logits.softmax(-1)
    y=F.one_hot(logits.argmax(-1),logits.shape[-1]).to(p.dtype)
    return y+p-p.detach() if torch.is_grad_enabled() else y


class DigitNet(nn.Module):
    """Both controls have identical flow, state size and parameter count."""
    def __init__(self,d,lexical="dense"):
        super().__init__()
        self.words=nn.Embedding(11+len(VOCAB),12,padding_idx=0)
        self.lexical=lexical
        if lexical=="dense":
            self.read=nn.Sequential(nn.Linear(6*12,d),nn.GELU(),nn.Linear(d,4))
        else:
            self.pair=nn.Sequential(nn.Linear(24,d),nn.GELU(),nn.Linear(d,d),nn.GELU())
            self.read=nn.Linear(d,4)
        self.core=nn.Sequential(nn.Linear(44,d),nn.GELU(),nn.Linear(d,d),nn.GELU(),
                                nn.Linear(d,20))

    def forward(self, initial, b, text, hints=None, force=0.):
        # Two embeddings enter as categorical probability vectors, not
        # numeric tensors used by an arithmetic program.
        last=F.one_hot(initial,10).float()
        x=self.words(text)
        if self.lexical=="dense":
            features=self.read(x.flatten(-2,-1))
        else:
            # Uniform learned filters for a token and its next neighbour.
            after=F.pad(x,(0,0,0,1))[:,:,1:]
            windows=self.pair(torch.cat((x,after),-1))
            features=self.read((windows*(text!=0).unsqueeze(-1)).sum(-2))
        letters=hard(features)
        other=F.one_hot(b,10).float()
        results=[]
        carry_logits=[]
        for j,(digit,op) in enumerate(zip(other.unbind(1),letters.unbind(1))):
            state=last.new_zeros((len(b),10))
            state[:,1]=1  # canonical zero carry
            payload=[]
            outputs=[]
            steps=[]
            for k,(a,n) in enumerate(zip(last.unbind(1),digit.unbind(1))):
                z,c=self.core(torch.cat((a,n,digit[:,0],state,op),-1)).split(10,-1)
                outputs.append(z)
                steps.append(c)
                payload.append(hard(z))
                state=hard(c)
                if hints is not None and force:
                    m=torch.rand((len(b),1),device=b.device)<force
                    state=torch.where(m,F.one_hot(hints[1][:,j,k],10).float(),state)
            last=torch.stack(payload,1)
            if hints is not None and force:
                m=torch.rand((len(b),1,1),device=b.device)<force
                last=torch.where(m,F.one_hot(hints[0][:,j],10).float(),last)
            results.append(torch.stack(outputs,1))
            carry_logits.append(torch.stack(steps,1))
        return torch.stack(results,1),torch.stack(carry_logits,1),features


def holdout(net):
    net.eval()
    out={}
    with torch.no_grad():
        for j,(k,l,w) in enumerate((("same",4,3),("composition",4,3),("longer",8,3),
                                    ("more_digits",4,6),("both",8,6),("word_order",4,3),("word_blind",4,3),("scale_holdout",12,8))):
            all_data=digit_data(np.random.default_rng(894809+j),640,l,w,k)
            cnt=np.zeros(l,np.int64)
            full=ops=0
            for group in zip(*(x.split(128) for x in all_data),strict=True):
                a,b,t,o,y,c=group
                z,_,p=net(a,b,t)
                correct=(z.argmax(-1)==y).all(-1)
                cnt+=correct.sum(0).numpy()
                full+=int(correct.all(1).sum())
                ops+=int((p.argmax(-1)==o).sum())
            out[k]=dict(n=640,exact_final=int(cnt[-1]),exact_trace=full,exact_each=cnt.tolist(),
                        operations_correct=ops,operation_total=640*l)
    return out


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    net=DigitNet(a.width,a.lexical)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    dest=a.out
    dest.mkdir(parents=True,exist_ok=True)
    contract=dict(arm=a.arm,width=a.width,seed=a.seed,batch=a.batch,version=1)
    if a.lexical!="dense":
        contract["lexical"]=a.lexical
    start=0
    history=[]
    if a.resume or a.restore:
        obj=(read_portable(a.restore) if a.restore else
             torch.load(dest/"resume.pt",weights_only=True,map_location="cpu"))
        if obj["contract"]!=contract:
            raise ValueError("changed experiment parameters")
        net.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        start=obj["step"]
        history=obj["history"]
        if a.steps<=start:
            raise ValueError("target step must exceed saved step")
    elif (dest/"resume.pt").exists():
        raise FileExistsError(dest)
    wall,cpu=time.perf_counter(),time.process_time()
    for step in range(start+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([421303,a.seed,step]))
        torch.manual_seed(239*a.seed+step)
        l=int(rng.integers(1,5))
        w=int(rng.integers(2,4))
        x,b,t,o,y,c=digit_data(rng,a.batch,l,w,"train")
        force=max(0.,.8*(1-step/3500)) if a.arm=="carry" else 0.
        z,k,p=net(x,b,t,(y,c) if a.arm=="carry" else None,force)
        if a.arm in ("carry","carry_free","trace"):
            carry_loss=.4*F.cross_entropy(k.flatten(0,-2),c.flatten()) if a.arm!="trace" else 0.
            loss=(F.cross_entropy(z.flatten(0,-2),y.flatten())
                  +carry_loss
                  +.15*F.cross_entropy(p.flatten(0,-2),o.flatten()))
        else:
            loss=F.cross_entropy(z[:,-1].flatten(0,-2),y[:,-1].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%200==0 or step==a.steps:
            history.append([step,float(loss.detach())])
            save(dest/"resume.pt",dict(model=net.state_dict(),optimizer=opt.state_dict(),
                                      step=step,contract=contract,history=history))
            print(json.dumps({"step":step,"loss":history[-1][1],"arm":a.arm}),flush=True)
    elapsed,spent=time.perf_counter()-wall,time.process_time()-cpu
    accuracy=holdout(net)
    weights=dest/"weights.npz"
    np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in net.state_dict().items()},
                       metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    result=dict(**contract,step=a.steps,parameters=sum(p.numel() for p in net.parameters()),
                wall_seconds=elapsed,cpu_seconds=spent,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                holdout=accuracy,sha256=sha256(weights.read_bytes()).hexdigest(),history=history)
    (dest/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("direct","carry","carry_free","trace"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=9000)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--lexical",choices=("dense","pairs"),default="dense")
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--threads",type=int,default=2)
    starting=p.add_mutually_exclusive_group()
    starting.add_argument("--resume",action="store_true")
    starting.add_argument("--restore",type=Path)
    a=p.parse_args()
    if not (1<=a.steps<=30000 and 1<=a.threads<=6 and 12<=a.width<=256 and 8<=a.batch<=384):
        p.error("bounded CPU training parameters")
    print(json.dumps(run(a),indent=2))
