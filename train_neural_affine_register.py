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
RINGS=("none","ordered","scrambled","dual","dual-scrambled","dual-routed","dual-shared")


class Register(nn.Module):
    """Neural step: typed instruction, argument and previous learned state only."""
    def __init__(self,width=WIDTH,modulus=P,ring="none"):
        super().__init__()
        self.modulus=modulus
        self.state=nn.Embedding(modulus,width)
        self.op=nn.Embedding(4,width)
        self.arg=nn.Embedding(modulus,width)
        self.mix=nn.Sequential(nn.Linear(width*3,width*2),nn.SiLU(),
                               nn.Linear(width*2,width),nn.SiLU())
        self.out=nn.Linear(width,modulus)
        dual=ring.startswith("dual")
        if (ring not in RINGS or (ring!="none" and width<(16 if dual else 8)) or
                (dual and modulus!=31)):
            raise ValueError("unregistered circular feature")
        self.ring_enabled=ring!="none"
        self.uses_step_ring=ring in ("dual-routed","dual-shared")
        if self.uses_step_ring:
            mask=torch.zeros((4,width))
            if ring=="dual-routed":
                mask[:2,:8]=1.
                mask[2:4,8:16]=1.
            else:
                mask[:,:16]=2**-.5
            self.register_buffer("step_ring_mask",mask,persistent=False)
        if self.ring_enabled:
            def circle(ids,d):
                angle=2*torch.pi*ids[:,None]*torch.arange(1,5)[None,:]/d
                return 1.5*torch.cat((angle.cos(),angle.sin()),dim=1)
            ids=(torch.randperm(modulus,generator=torch.Generator().manual_seed(280617))
                 if ring=="scrambled" else torch.arange(modulus))
            code=circle(ids,modulus)
            if dual:
                # A fixed unary positional code, never a pair-dependent arithmetic rule.
                # The zero state receives an all-zero code in this second geometry.
                period=modulus-1
                cycle=[pow(3,n,modulus) for n in range(period)]
                if len(set(cycle))!=period:raise ValueError("invalid fixed unary basis")
                positions=(torch.randperm(period,generator=torch.Generator().manual_seed(506611))
                           if ring=="dual-scrambled" else torch.arange(period))
                extra=torch.zeros((modulus,8))
                extra[cycle]=circle(positions,period)
                code=torch.cat((code,extra),dim=1)
            self.register_buffer("circular_code",F.pad(code,(0,width-code.shape[1])),persistent=False)

    def forward(self,start,code,argument,arm):
        if arm not in (*TAGS,"hard-indexed") or code.ndim!=2 or code.shape!=argument.shape or start.shape!=(code.shape[0],):
            raise ValueError("invalid typed instruction batch")
        if arm=="hard-indexed" and self.training:raise ValueError("indexed hard route is inference-only")
        if self.uses_step_ring:
            return self.stepwise_ring(start,code,argument,arm)
        matrix=self.state.weight+self.circular_code if self.ring_enabled else self.state.weight
        h=F.embedding(start,matrix) if self.ring_enabled else self.state(start)
        cached_op=self.op(code)
        cached_arg=(F.embedding(argument,self.arg.weight+self.circular_code) if self.ring_enabled else self.arg(argument))
        ans=[]
        for j in range(code.shape[1]):
            z=self.out(self.mix(torch.cat((h,cached_op[:,j],cached_arg[:,j]),-1)))
            if arm=="hard-indexed":
                h=F.embedding(z.argmax(-1),matrix)
            else:
                p=z.softmax(-1)
                chosen=F.one_hot(p.argmax(-1),num_classes=self.modulus).to(p)
                q=p+(chosen-p).detach() if arm=="hard" else p
                h=q@matrix
            ans.append(z)
        return torch.stack(ans,1)


    def stepwise_ring(self,start,code,argument,arm):
        h=self.state(start)
        unary=F.embedding(start,self.circular_code)
        oh=self.op(code)
        ka=self.arg(argument)
        aux=F.embedding(argument,self.circular_code)
        gate=F.embedding(code,self.step_ring_mask)
        outputs=[]
        for j in range(code.shape[1]):
            mask=gate[:,j]
            hs=h+unary*mask
            ks=ka[:,j]+aux[:,j]*mask
            z=self.out(self.mix(torch.cat((hs,oh[:,j],ks),-1)))
            if arm=="hard-indexed":
                chosen=z.argmax(-1)
                h=self.state(chosen)
                unary=F.embedding(chosen,self.circular_code)
            else:
                prob=z.softmax(-1)
                hard=F.one_hot(prob.argmax(-1),num_classes=self.modulus).to(prob)
                q=prob+(hard-prob).detach() if arm=="hard" else prob
                h=q@self.state.weight
                unary=q@self.circular_code
            outputs.append(z)
        return torch.stack(outputs,1)


def allowed(body,part):
    """Same instruction sequence cannot occur across short fit and eval for any start."""
    if len(body)==1:return part=="fit"
    if part=="long":return len(body)>4
    h=sha256(bytes(x for pair in body for x in pair)).digest()[0]
    return h<224 if part=="fit" else h>=224


def case_body(rng,n,modulus=P):
    ops=list(map(int,rng.integers(0,4,n)))
    return tuple((o,int(rng.integers(0 if o<2 else 1,modulus))) for o in ops)


def sequence_labels(x,body,modulus=P):
    """Gold only: scalar transitions and independent affine composition agree."""
    coeff,shift=1,0
    out=[]
    for op,k in body:
        if op==0:
            x=(x+k)%modulus
            a,b=1,k
        elif op==1:
            x=(x-k)%modulus
            a,b=1,-k
        elif op==2:
            x=(x*k)%modulus
            a,b=k,0
        elif op==3 and k:
            x=(x*pow(k,-1,modulus))%modulus
            a,b=pow(k,modulus-2,modulus),0
        else:
            raise ValueError("not a defined field step")
        coeff,shift=(a*coeff)%modulus,(a*shift+b)%modulus
        out.append(x)
    return tuple(out),(coeff,shift)


def sample(n,count,rng,part,reverse=False,*,modulus=P):
    """Return typed tensors, offline gold and a deterministic input fingerprint."""
    pack=[];targets=[];seen=set()
    while len(pack)<count:
        body=case_body(rng,n//2 if reverse else n,modulus)
        if reverse:
            opposite={0:1,1:0,2:3,3:2}
            body+=tuple((opposite[o],k) for o,k in reversed(body))
        if not allowed(body,part):continue
        x=int(rng.integers(0,modulus))
        key=(x,body)
        if part!="fit" and key in seen:continue
        seen.add(key)
        z,(a,b)=sequence_labels(x,body,modulus)
        if (a*x+b)%modulus!=z[-1] or (reverse and x!=z[-1]):raise ValueError("independent affine check failed")
        pack.append(key);targets.append(z)
    ids=torch.tensor([x for x,_ in pack],dtype=torch.long)
    moves=torch.tensor([body for _,body in pack],dtype=torch.long)
    return (ids,moves[:,:,0].contiguous(),moves[:,:,1].contiguous(),torch.tensor(targets)),pack


def evaluated_panels(modulus=P):
    out={}
    for tag,n,rev in (("length2",2,False),("length4",4,False),("length8",8,False),
                      ("length16",16,False),("reverse16",16,True)):
        part="eval" if n<=4 else "long"
        rows,raw=sample(n,1024,np.random.default_rng(np.random.SeedSequence([901700,n,rev])),part,rev,modulus=modulus)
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


def teacher_logits(model,start,code,argument,targets,arm):
    """Training-only reference input: model inference itself never takes labels."""
    if not model.training or targets.shape!=code.shape:
        raise ValueError("checked state is a training-only view")
    states=torch.cat((start[:,None],targets[:,:-1]),dim=1)
    result=model(states.flatten(),code.reshape(-1,1),argument.reshape(-1,1),arm)
    return result.reshape(*code.shape,model.modulus)


def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed)
    started,cpu=perf_counter(),process_time()
    model=Register(modulus=args.modulus,ring=args.ring)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    checkpoint=p/"resume.pt"
    hashes=lambda n:sha256(b"".join(t.detach().numpy().tobytes() for t in n.state_dict().values())).hexdigest()
    contract=dict(arm=args.arm,seed=args.seed,steps=args.steps,threads=args.threads,batch=BATCH,width=WIDTH,
                  version=1,initial_sha256=hashes(model),fit_partition="sequence hash byte <224, length 1-4")
    if args.modulus!=P:contract["modulus"]=args.modulus
    if args.ring!="none":contract["ring"]=args.ring
    if args.training_state!="free":contract["training_state"]=args.training_state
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
        (x,op,k,y),_=sample(n,BATCH,rng,"fit",modulus=args.modulus)
        z=(teacher_logits(model,x,op,k,y,args.arm) if args.training_state=="teacher" else model(x,op,k,args.arm))
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%200==0 or step==args.steps:
            h.append(dict(step=step,loss=float(loss.detach())))
            save(checkpoint,dict(step=step,history=h,contract=contract,model=model.state_dict(),optimizer=opt.state_dict()))
    tr=perf_counter()-started
    panels=evaluated_panels(args.modulus)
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
    p.add_argument("--modulus",type=int,choices=(17,31),default=17)
    p.add_argument("--ring",type=str,choices=RINGS,default="none")
    p.add_argument("--training-state",choices=("free","teacher"),default="free")
    p.add_argument("--steps",type=int,default=1600)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=2400:p.error("bounded starter study")
    print(json.dumps(run(a),indent=2,allow_nan=False))
