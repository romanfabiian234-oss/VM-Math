"""Train from scratch on textual modular arithmetic. No solver in forward/inference."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# The grammar supplies only boundaries between clauses; it does not identify
# arithmetic operations for the model. Numbers are two individual digit tokens.
P=(
  (("add", "@", "to", "balance"),("increase","balance","by","@")),
  (("subtract","@","from","balance"),("decrease","balance","by","@")),
  (("subtract","balance","from","@"),("take","balance","away","from","@")),
  (("multiply","balance","by","@"),("scale","balance","by","@")),
)
SHIFT=(
  ("to","balance","add","@"),
  ("from","balance","subtract","@"),
  ("from","@","subtract","balance"),
  ("by","@","multiply","balance"),
)
VOCAB={w:i+11 for i,w in enumerate(sorted({w for forms in P for t in forms for w in t}-{"@"}))}
VERS=1
HOLD_PAIR=(3,2)
ARMS=("final","trace","bottleneck")


def make(r, n, length, split):
    a=r.integers(0,100,n)
    op=r.integers(0,4,(n,length))
    if split=="composition":
        k=r.integers(0,length-1,n)
        op[np.arange(n),k]=HOLD_PAIR[0]
        op[np.arange(n),k+1]=HOLD_PAIR[1]
    else:
        # Do not train on multiply followed by reversed subtraction.
        for i in range(1,length):
            mask=(op[:,i-1]==HOLD_PAIR[0])&(op[:,i]==HOLD_PAIR[1])
            op[mask,i]=0
    b=r.integers(0,100,(n,length))
    values=np.empty((n,length),np.int64)
    s=a.copy()
    for j in range(length):
        v=b[:,j]
        o=op[:,j]
        s=np.where(o==0,s+v,np.where(o==1,s-v,np.where(o==2,v-s,s*v)))%100
        values[:,j]=s
    raw=np.zeros((n,length,7),np.int64)
    var=r.integers(0,2,(n,length))
    # Vectorize by fixed phrase pattern; preserve token positions of digits.
    for k in range(4):
        for m,t in enumerate(P[k] if split!="word_order" else (SHIFT[k],SHIFT[k])):
            at=(op==k)&(var==m)
            q=b[at]
            j=0
            for w in t:
                if w=="@":
                    raw[:,:,j][at]=1+q//10
                    raw[:,:,j+1][at]=1+q%10
                    j+=2
                else:
                    raw[:,:,j][at]=VOCAB[w]
                    j+=1
    return tuple(torch.from_numpy(x) for x in (np.stack((a//10,a%10),-1),
                  raw,np.stack((values//10,values%10),-1)))


class Net(nn.Module):
    def __init__(self,d, arm):
        super().__init__()
        self.arm=arm
        self.words=nn.Embedding(11+len(VOCAB),12,padding_idx=0)
        self.initialize=nn.Linear(20,d)
        self.read=nn.Sequential(nn.Linear(7*12,d),nn.GELU(),nn.Linear(d,d))
        self.cell=nn.GRUCell(d,d)
        self.out=nn.Linear(d,20)
        # Exists in all arms for equal parameter budgets.
        self.state=nn.Linear(20,d)

    def forward(self, initial, x):
        init=F.one_hot(initial,10).reshape(len(x),20).float()
        h=self.initialize(init)
        symbols=self.read(self.words(x).flatten(-2,-1))
        bank=[]
        for item in symbols.unbind(1):
            h=self.cell(item,h)
            z=self.out(h).reshape(len(x),2,10)
            bank.append(z)
            if self.arm=="bottleneck":
                p=z.softmax(-1)
                hard=F.one_hot(z.argmax(-1),10).to(z.dtype)
                choice=hard+p-p.detach() if self.training else hard
                h=self.state(choice.flatten(1))
        return torch.stack(bank,1)


def save(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)


def checkpoint(root, model, optimizer, step, contract, history):
    save(root/"resume.pt",dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                              step=step,contract=contract,history=history))


def eval_panel(model):
    model.eval()
    cases=(("familiar",4),("composition",4),("longer",6),("longest",8),("word_order",4))
    d={}
    with torch.no_grad():
        for i,(group,length) in enumerate(cases):
            xs=make(np.random.default_rng(661337+i),640,length,group)
            z=torch.cat([model(a,x).argmax(-1) for a,x in zip(xs[0].split(128),xs[1].split(128))])
            correct=(z==xs[2]).all(-1)
            d[group]=dict(n=len(z),exact_final=int(correct[:,-1].sum()),exact_trace=int(correct.all(-1).sum()),
                          correct_each=correct.sum(0).tolist())
    return d


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    d=args.width
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    contract=dict(version=VERS,arm=args.arm,seed=args.seed,width=d,batch=args.batch)
    net=Net(d,args.arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    step=0
    history=[]
    if args.resume:
        saved=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
        if saved["contract"]!=contract:
            raise ValueError("incompatible checkpoint")
        step=saved["step"]
        history=saved["history"]
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
    elif (root/"resume.pt").exists():
        raise FileExistsError("choose a new output or resume")
    wall=time.perf_counter()
    cpu=time.process_time()
    net.train()
    for step in range(step+1,args.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,step,812]))
        # Mix lengths at every training stage so longer tasks don't hide
        # deteriorating performance on short ones.
        length=int(rng.integers(1,5))
        a,x,y=make(rng,args.batch,length,"train")
        z=net(a,x)
        if args.arm=="final":
            z=z[:,-1]
            y=y[:,-1]
        loss=F.cross_entropy(z.reshape(-1,10),y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%200==0 or step==args.steps:
            history.append([step,float(loss.detach())])
            checkpoint(root,net,opt,step,contract,history)
            print(json.dumps({"step":step,"loss":history[-1][1],"arm":args.arm}),flush=True)
    train_wall=time.perf_counter()-wall
    train_cpu=time.process_time()-cpu
    hold=eval_panel(net)
    path=root/"weights.npz"
    with path.open("wb") as f:
        np.savez_compressed(f,**{k:v.detach().numpy() for k,v in net.state_dict().items()},
                           metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    result=dict(**contract,total_steps=step,weights_raw_bytes=sum(t.numel()*t.element_size() for t in net.parameters()),
                parameters=sum(t.numel() for t in net.parameters()),sha256=sha256(path.read_bytes()).hexdigest(),
                cpu_seconds=train_cpu,wall_seconds=train_wall,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                torch=torch.__version__,holdout=hold,history=history)
    (root/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=6000)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--width",type=int,default=48)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not (1<=a.steps<=30000 and 1<=a.threads<=6 and 12<=a.width<=256 and 8<=a.batch<=384):
        p.error("bounded CPU training parameters")
    print(json.dumps(run(a),indent=2))
