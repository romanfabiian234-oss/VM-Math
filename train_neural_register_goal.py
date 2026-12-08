"""CPU goal-conditioned pointer policy for bounded typed register actions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model


SCHEMA="vm-register-goal-linker-v1"
ARMS=("full","permuted")
REGS=6
MAX_MENU=8
VALUE_CAP=127
WORD=10
DIM=32
BATCH=48


def _integer(x):
    return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))


def _number(v):
    if not _integer(v) or not -VALUE_CAP<=v<=VALUE_CAP:
        raise ValueError("register value outside signed training envelope")
    a=abs(int(v))
    return (v/VALUE_CAP,a/VALUE_CAP,float(v<0),*((a>>i)&1 for i in range(6,-1,-1)))


def encode_inputs(state,menu,goal):
    """Encode caller visible state and typed sources, not outcomes or hint paths."""
    if not isinstance(state,(list,tuple,np.ndarray)) or len(state)!=REGS:
        raise ValueError("expected six registers")
    if not isinstance(menu,(list,tuple)) or not 1<=len(menu)<=MAX_MENU:
        raise ValueError("invalid register-action menu")
    actions=[]
    seen=set()
    for act in menu:
        if (not isinstance(act,(tuple,list)) or len(act)!=4 or act[0] not in ("+","-")
                or any(not _integer(v) or not 0<=v<REGS for v in act[1:])):
            raise ValueError("invalid typed register action")
        key=(int(act[0]=="-"),*(int(v) for v in act[1:]))
        if key in seen:
            raise ValueError("duplicate typed menu action")
        seen.add(key);actions.append(key)
    if not isinstance(goal,(list,tuple)) or not 1<=len(goal)<=3:
        raise ValueError("expected one to three register setpoints")
    g={}
    for pair in goal:
        if (not isinstance(pair,(tuple,list)) or len(pair)!=2
                or not _integer(pair[0]) or not 0<=pair[0]<REGS or pair[0] in g):
            raise ValueError("invalid or duplicate goal register")
        g[int(pair[0])]=_number(pair[1])
    inputs=np.asarray([_number(v)+g.get(i,(0,)*WORD)+(int(i in g),) for i,v in enumerate(state)],dtype=np.float32)
    return inputs,np.asarray(actions,dtype=np.int64)


def collate(rows):
    b=len(rows)
    m=max(len(x[1]) for x in rows)
    registers=np.stack([x[0] for x in rows])
    menu=np.zeros((b,m,4),dtype=np.int64)
    valid=np.zeros((b,m),dtype=bool)
    y=np.zeros((b,m+1),dtype=bool)
    for i,row in enumerate(rows):
        n=len(row[1]);menu[i,:n]=row[1];valid[i,:n]=True
        if len(row)>2:
            for k in row[2]:
                y[i,m if k==n else k]=True
    return tuple(torch.from_numpy(z) for z in (registers,menu,valid,y))


class GoalPolicy(nn.Module):
    """Shared register and typed action scoring; no arithmetic guard in policy."""
    def __init__(self):
        super().__init__()
        self.register=nn.Sequential(nn.Linear(2*WORD+4,DIM),nn.Tanh(),nn.Linear(DIM,DIM))
        self.context=nn.Sequential(nn.Linear(2*DIM,DIM),nn.Tanh())
        self.operator=nn.Embedding(2,8)
        self.action=nn.Sequential(nn.Linear(6*DIM+11,DIM*2),nn.Tanh(),nn.Linear(DIM*2,1))
        self.stop=nn.Sequential(nn.Linear(2*DIM,DIM),nn.Tanh(),nn.Linear(DIM,1))

    def forward(self,registers,menu,valid):
        op,dst,l,r=menu.unbind(-1)
        typ=valid.to(registers.dtype)
        number=typ.sum(-1,keepdim=True).clamp_min(1)
        # Menu structure is public. Node representations share weights
        # across register identities and are invariant to menu order.
        shape=(len(menu),REGS)
        writes=registers.new_zeros(shape).scatter_add(-1,dst,typ)/number
        reads=registers.new_zeros(shape).scatter_add(-1,l,typ).scatter_add(-1,r,typ)/(2*number)
        minus=registers.new_zeros(shape).scatter_add(-1,dst,typ*(op==1))/number
        net=self.register(torch.cat((registers,torch.stack((writes,reads,minus),dim=-1)),dim=-1))
        flags=registers[...,2*WORD:2*WORD+1]
        selected=(net*flags).sum(1)/flags.sum(1).clamp_min(1)
        scope=self.context(torch.cat((net.mean(1),selected),dim=-1))
        bid=torch.arange(len(net),device=net.device)[:,None]
        d,a,b=net[bid,dst],net[bid,l],net[bid,r]
        order=(op==1).unsqueeze(-1)
        diff=(a-b)*order
        alias=torch.stack(((dst==l).to(typ)+(dst==r).to(typ),
                           ((dst==l).to(typ)-(dst==r).to(typ))*(op==1),(l==r).to(typ)),dim=-1)
        u=self.action(torch.cat((d,a+b,(a-b).abs(),a*b,diff,scope[:,None].expand_as(d),
                                 self.operator(op),alias),dim=-1)).squeeze(-1)
        stop=self.stop(torch.cat((scope,selected),dim=-1))
        return torch.cat((u.masked_fill(~valid,-1e4),stop),dim=-1)


def load_policy(path):
    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid register-goal policy checkpoint")
    model=GoalPolicy()
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_policy(model,state,menu,goal):
    """Return menu logits in caller order then STOP; no forced completion."""
    x=encode_inputs(state,menu,goal)
    batch=collate([x])
    dev=model.operator.weight.device
    return model(*(t.to(dev) for t in batch[:3]))[0].tolist()


def _normalize_actions(actions,n,terminal):
    if not isinstance(actions,(list,tuple,set)):
        raise ValueError("invalid offline action set")
    raw=[]
    for act in actions:
        if act is None or (isinstance(act,str) and act.upper()=="STOP"):
            raw.append(n)
        elif type(act) is int and 0<=act<=n:
            raw.append(act)
        else:
            raise ValueError("invalid offline action index")
    z=tuple(sorted(set(raw)))
    if terminal:
        if z and z!=(n,):
            raise ValueError("computed goal received non-STOP supervision")
        return (n,)
    if not z or n in z:
        raise ValueError("missing feasible nonterminal shortest actions")
    return z


def _raw_teacher(seed,parents):
    from vm_register_goal_training import teach_states,training_rows
    raw=training_rows(seed,parents=parents)
    groups={}
    for row in raw:
        groups.setdefault(row["parent"],[]).append(row)
    if (len(groups)!=parents or any(len(v)!=2 for v in groups.values())
            or len({r["id"] for r in raw})!=len(raw)):
        raise ValueError("unpaired register goals")
    data=[]
    for pair in groups.values():
        u,v=pair
        if (u["initial"]!=v["initial"] or u["menu"]!=v["menu"] or u["goal"]==v["goal"]):
            raise ValueError("goals are not a matched source/menu pair")
        for row,other in ((u,v),(v,u)):
            samples=teach_states(row)
            if not samples or ("teaching" in row and samples!=row["teaching"]):
                raise ValueError("missing or unstable shortest-step teacher")
            for ds in samples:
                state=ds["state"]
                terminal=all(state[r]==value for r,value in row["goal"])
                if type(ds["remaining"]) is not int or not 0<=ds["remaining"]<=row["cap"] or (
                        terminal!=(ds["remaining"]==0)):
                    raise ValueError("shortest-step remaining budget inconsistent")
                want=_normalize_actions(ds["actions"],len(row["menu"]),terminal)
                # Offline only: independently verify each typed successor.
                if not terminal:
                    if len(want)!=len(ds["next_states"]) or len(ds["actions"])!=len(want):
                        raise ValueError("incomplete teacher decision set")
                    for move,successor in zip(ds["actions"],ds["next_states"],strict=True):
                        op,dst,left,right=row["menu"][move]
                        num=state[left]+state[right] if op=="+" else state[left]-state[right]
                        check=list(state);check[dst]=num
                        if (not -VALUE_CAP<=num<=VALUE_CAP or num==state[dst]
                                or tuple(check)!=tuple(successor)):
                            raise ValueError("teacher transition failed independent arithmetic check")
                elif ds["next_states"]:
                    raise ValueError("unexpected transition after completed goal")
                data.append(dict(id=row["id"],parent=row["parent"],state=state,menu=row["menu"],
                                 goal=row["goal"],peer_goal=other["goal"],actions=want,
                                 remaining=ds["remaining"]))
    if not data or not any(len(z["actions"])>1 for z in data):
        raise ValueError("expected multi-action shortest supervision")
    return raw,data


def _sha(x):
    return sha256(x).hexdigest()


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    raw,teacher=_raw_teacher(a.seed,a.parents)
    chosen="goal" if a.arm=="full" else "peer_goal"
    rows=[(*encode_inputs(z["state"],z["menu"],z[chosen]),z["actions"]) for z in teacher]
    index={}
    for i,r in enumerate(teacher):
        index.setdefault(r["id"],[]).append(i)
    picks=list(index.values())
    def draw(j):
        rng=np.random.default_rng(np.random.SeedSequence([730219,a.seed,j]))
        return [int(rng.choice(picks[k])) for k in rng.integers(0,len(picks),BATCH)]
    order=sha256()
    for j in range(1,a.steps+1):
        order.update(np.asarray(draw(j),dtype="<i8").tobytes())
    torch.manual_seed(a.seed)
    model=GoalPolicy()
    stats=dict(rows=len(raw),parents=a.parents,teacher_states=len(teacher),
               multi_action=sum(len(z["actions"])>1 for z in teacher),
               terminal=sum(z["actions"]==(len(z["menu"]),) for z in teacher))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,lr=.004,
             batch_size=BATCH,weight_decay=.01,conditioning=chosen,coverage=stats,
             data_sha256=_sha(_json(raw)),teacher_sha256=_sha(_json(teacher)),
             input_sha256=_sha(_json([[z[0].tolist(),z[1].tolist()] for z in rows])),
             order_sha256=order.hexdigest(),code_sha256=_sha(Path(__file__).read_bytes()),
             generator_sha256=_sha(Path(__file__).with_name("vm_register_goal_training.py").read_bytes()),
             initial_sha256=_sha(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())),
             parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed register-goal resume contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,h=0,[]
    prior_c=sum(x["segment_cpu"] for x in h)
    prior_t=sum(x["segment_wall"] for x in h)
    last_c,last_t=c,t
    model.train()
    for j in range(old+1,a.steps+1):
        b=collate([rows[k] for k in draw(j)])
        y=model(*b[:3])
        loss=(y.logsumexp(-1)-y.masked_fill(~b[3],-1e4).logsumexp(-1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%75==0 or j==a.steps:
            cc,tt=process_time(),perf_counter()
            exact=b[3].gather(1,y.argmax(-1,keepdim=True)).sum()
            h.append(dict(step=j,loss=float(loss.detach()),exact=int(exact),count=len(y),
                          segment_cpu=cc-last_c,segment_wall=tt-last_t))
            save(cp,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),history=h,contract=cfg))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            last_c,last_t=cc,tt
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    out=dict(config=cfg,results=stats,steps=a.steps,starting_step=old,history=h,weights_sha256=_sha(p.read_bytes()),
             cpu_seconds=prior_c+process_time()-c,wall_seconds=prior_t+perf_counter()-t,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--parents",type=int,default=128)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=350 or not 8<=a.parents<=300:p.error("bounded register goal fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
