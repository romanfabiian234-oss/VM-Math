"""From-scratch learned arithmetic register; exact rules only in labels and audits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save

P=17
WIDTH=48
BATCH=96
TAGS=("soft","hard")


class Register(nn.Module):
    """Neural step: typed instruction, argument and previous learned state only."""
    def __init__(self,width=WIDTH):
        super().__init__()
        self.state=nn.Embedding(P,width)
        self.op=nn.Embedding(4,width)
        self.arg=nn.Embedding(P,width)
        self.mix=nn.Sequential(nn.Linear(width*3,width*2),nn.SiLU(),
                               nn.Linear(width*2,width),nn.SiLU())
        self.out=nn.Linear(width,P)

    def forward(self,start,code,argument,arm):
        if arm not in TAGS or code.ndim!=2 or code.shape!=argument.shape or start.shape!=(code.shape[0],):
            raise ValueError("invalid typed instruction batch")
        h=self.state(start)
        cached_op=self.op(code)
        cached_arg=self.arg(argument)
        ans=[]
        for j in range(code.shape[1]):
            z=self.out(self.mix(torch.cat((h,cached_op[:,j],cached_arg[:,j]),-1)))
            p=z.softmax(-1)
            chosen=F.one_hot(p.argmax(-1),num_classes=P).to(p)
            q=p+(chosen-p).detach() if arm=="hard" else p
            h=q@self.state.weight
            ans.append(z)
        return torch.stack(ans,1)


def allowed(body,part):
    """Same instruction sequence cannot occur across short fit and eval for any start."""
    if len(body)==1:return part=="fit"
    if part=="long":return len(body)>4
    h=sha256(bytes(x for pair in body for x in pair)).digest()[0]
    return h<224 if part=="fit" else h>=224


def case_body(rng,n):
    ops=list(map(int,rng.integers(0,4,n)))
    return tuple((o,int(rng.integers(0 if o<2 else 1,P))) for o in ops)


def sequence_labels(x,body):
    """Gold only: scalar transitions and independent affine composition agree."""
    coeff,shift=1,0
    out=[]
    for op,k in body:
        if op==0:
            x=(x+k)%P
            a,b=1,k
        elif op==1:
            x=(x-k)%P
            a,b=1,-k
        elif op==2:
            x=(x*k)%P
            a,b=k,0
        elif op==3 and k:
            x=(x*pow(k,-1,P))%P
            a,b=pow(k,P-2,P),0
        else:
            raise ValueError("not a defined field step")
        coeff,shift=(a*coeff)%P,(a*shift+b)%P
        out.append(x)
    return tuple(out),(coeff,shift)


def sample(n,count,rng,part,reverse=False):
    """Return typed tensors, offline gold and a deterministic input fingerprint."""
    pack=[];targets=[];seen=set()
    while len(pack)<count:
        body=case_body(rng,n//2 if reverse else n)
        if reverse:
            opposite={0:1,1:0,2:3,3:2}
            body+=tuple((opposite[o],k) for o,k in reversed(body))
        if not allowed(body,part):continue
        x=int(rng.integers(0,P))
        key=(x,body)
        if part!="fit" and key in seen:continue
        seen.add(key)
        z,(a,b)=sequence_labels(x,body)
        if (a*x+b)%P!=z[-1] or (reverse and x!=z[-1]):raise ValueError("independent affine check failed")
        pack.append(key);targets.append(z)
    ids=torch.tensor([x for x,_ in pack],dtype=torch.long)
    moves=torch.tensor([body for _,body in pack],dtype=torch.long)
    return (ids,moves[:,:,0].contiguous(),moves[:,:,1].contiguous(),torch.tensor(targets)),pack


def evaluated_panels():
    out={}
    for tag,n,rev in (("length2",2,False),("length4",4,False),("length8",8,False),
                      ("length16",16,False),("reverse16",16,True)):
        part="eval" if n<=4 else "long"
        rows,raw=sample(n,1024,np.random.default_rng(np.random.SeedSequence([901700,n,rev])),part,rev)
        dg=sha256(json.dumps(raw,separators=(",",":")).encode()).hexdigest()
        out[tag]=(rows,dg)
    return out


@torch.inference_mode()
def measure(net,data,arm):
    x,op,k,y=data
    start=perf_counter()
    hits=[net(x[j:j+256],op[j:j+256],k[j:j+256],arm).argmax(-1).eq(y[j:j+256])
          for j in range(0,len(x),256)]
    h=torch.cat(hits)
    return dict(rows=len(x),strict=int(h.all(-1).sum()),final=int(h[:,-1].sum()),
                by_step=h.sum(0).tolist(),wall_seconds=perf_counter()-start)


def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed)
    started,cpu=perf_counter(),process_time()
    model=Register()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    checkpoint=p/"resume.pt"
    hashes=lambda n:sha256(b"".join(t.detach().numpy().tobytes() for t in n.state_dict().values())).hexdigest()
    contract=dict(arm=args.arm,seed=args.seed,steps=args.steps,threads=args.threads,batch=BATCH,width=WIDTH,
                  version=1,initial_sha256=hashes(model),fit_partition="sequence hash byte <224, length 1-4")
    if args.resume:
        d=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if d["contract"]!=contract or not 0<d["step"]<=args.steps:raise ValueError("checkpoint contract changed")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"])
        last,h=d["step"],d["history"]
    else:
        if checkpoint.exists():raise FileExistsError(checkpoint)
        last,h=0,[]
    for step in range(last+1,args.steps+1):
        n=(step-1)%4+1
        rng=np.random.default_rng(np.random.SeedSequence([830171,args.seed,step]))
        (x,op,k,y),_=sample(n,BATCH,rng,"fit")
        z=model(x,op,k,args.arm)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%200==0 or step==args.steps:
            h.append(dict(step=step,loss=float(loss.detach())))
            save(checkpoint,dict(step=step,history=h,contract=contract,model=model.state_dict(),optimizer=opt.state_dict()))
    tr=perf_counter()-started
    panels=evaluated_panels()
    metrics={}
    for arm in TAGS:
        metrics[arm]={k:dict(measure(model,data,arm),input_sha256=dg) for k,(data,dg) in panels.items()}
    w=p/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{n:t.detach().numpy() for n,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=contract,steps=args.steps,starting_step=last,history=h,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                learned_parameters=sum(k.numel() for k in model.parameters()),metrics=metrics,
                train_wall_seconds=tr,wall_seconds=perf_counter()-started,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    temp=p/"result.tmp";temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");temp.replace(p/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=TAGS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=1600)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=2400:p.error("bounded starter study")
    print(json.dumps(run(a),indent=2,allow_nan=False))
