"""Matched CPU neural proposal of unit-aware plans; exact calculation is separate."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_neural_unit_program_preflight import dimension_scoped_targets
from exact_units import U, spec
from learned_arithmetic_chain import save
from neural_unit_program_contract import OPS, candidate_programs, identity, public_candidates
from portable_optimizer import public_model
from vm_unit_program_training_data import training_rows


SCHEMA="vm-unit-program-linker-v1"
ARMS=("linked","detached")
TOK=re.compile(r"\w+|[^\w\s]",re.UNICODE)
D=24
CHARS=18
AUX_WEIGHT=.35
ATOMS={w:i+1 for i,w in enumerate(sorted(U))}
SCALES={v:i for i,v in enumerate(sorted(
    {x[1] for x in U.values()}|{x[1]/y[1] for x,y in product(U.values(),repeat=2)}))}
N_SCALE=len(SCALES)


def _tokens(text,limit):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("expected nonempty unit-program text")
    raw=list(TOK.finditer(text))
    if not 1<=len(raw)<=limit:
        raise ValueError("too many unit-program tokens")
    enc=[]
    for x in raw:
        b=x.group().casefold().encode("utf-8")
        # Retain both suffix and prefix of an unusually long word.
        if len(b)>CHARS:
            b=b[:CHARS//2]+b[-(CHARS-CHARS//2):]
        enc.append([v+1 for v in b])
    return raw,enc


def _token_span(steps,start,end):
    used=[i for i,m in enumerate(steps) if m.start()<end and start<m.end()]
    if not used:
        raise ValueError("unmapped physical quantity span")
    return used[0],used[-1]+1


def _typed_unit(unit):
    if unit is None:
        return (-100,)*4,-100
    dim,scale=spec(unit)
    if any(not -1<=d<=1 for d in dim):
        raise ValueError("unit outside dimension alphabet")
    return tuple(d+1 for d in dim),SCALES[scale]


def _unit_atoms(u):
    n,_,d=u.partition("/")
    return ATOMS[n],ATOMS[d] if d else 0


def encode_row(row,*,supervised=False):
    """Raw text + dimension-scoped candidates only; gold is optional fit data."""
    pub=public_candidates(row)
    candidates=tuple(pub)
    ids={x:i for i,x in enumerate(candidates)}
    steps,story=_tokens(row["story"],320)
    _,query=_tokens(row["query"],128)
    spans=[_token_span(steps,*pub[x]["span"]) for x in candidates]
    targets=dimension_scoped_targets(row,pub)
    programs=list(candidate_programs(row,targets))
    if len(programs)>8192:
        raise ValueError("too many unit programs")
    plans=[(OPS.index(p["op"]),ids[p["left_id"]],ids[p["right_id"]],*_unit_atoms(p["unit"])) for p in programs]
    z=dict(story=story,query=query,spans=spans,programs=programs,plans=plans)
    if supervised:
        if "program" not in row:
            raise ValueError("missing training program label")
        gold=identity(row["program"])
        hit=[i for i,p in enumerate(programs) if identity(p)==gold]
        if gold is not None and len(hit)!=1:
            raise ValueError("positive training program absent or duplicated")
        z["gold"]=hit[0] if gold is not None else -1
        z["source_units"]=[_typed_unit(pub[x]["unit"]) for x in candidates]
        z["target_unit"]=_typed_unit(None if gold is None else row["program"]["unit"])
    return z


def collate(rows):
    b=len(rows)
    s=max(len(z["story"]) for z in rows)
    q=max(len(z["query"]) for z in rows)
    m=max(len(z["spans"]) for z in rows)
    n=max(1,max(len(z["plans"]) for z in rows))
    story=np.zeros((b,s,CHARS),np.int64)
    query=np.zeros((b,q,CHARS),np.int64)
    span=np.zeros((b,m,2),np.int64)
    plans=np.zeros((b,n,5),np.int64)
    valid=np.zeros((b,n),bool)
    gold=np.full(b,-100,np.int64)
    source_dim=np.full((b,m,4),-100,np.int64)
    source_scale=np.full((b,m),-100,np.int64)
    target_dim=np.full((b,4),-100,np.int64)
    target_scale=np.full(b,-100,np.int64)
    for i,z in enumerate(rows):
        for j,t in enumerate(z["story"]):story[i,j,:len(t)]=t
        for j,t in enumerate(z["query"]):query[i,j,:len(t)]=t
        span[i,:len(z["spans"])]=z["spans"]
        if z["plans"]:
            plans[i,:len(z["plans"])]=z["plans"]
            valid[i,:len(z["plans"])]=True
        if "gold" in z:
            gold[i]=n if z["gold"]<0 else z["gold"]
            for j,(d,p) in enumerate(z["source_units"]):
                source_dim[i,j]=d;source_scale[i,j]=p
            target_dim[i],target_scale[i]=z["target_unit"]
    return {k:torch.from_numpy(v) for k,v in dict(story=story,query=query,span=span,plans=plans,valid=valid,
            gold=gold,source_dim=source_dim,source_scale=source_scale,target_dim=target_dim,
            target_scale=target_scale).items()}


class UnitProgramLinker(nn.Module):
    """Word-aligned byte context, physical pointer pairs, and full unit programs."""
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,D,padding_idx=0)
        self.char_pos=nn.Embedding(CHARS,D)
        self.conv=nn.ModuleList(nn.Conv1d(D,D,5,padding=2*d,dilation=d) for d in (1,2))
        self.norm=nn.LayerNorm(D)
        self.read=nn.Linear(D,D,bias=False)
        self.operator=nn.Embedding(len(OPS),8)
        self.unit=nn.Embedding(len(ATOMS)+1,8,padding_idx=0)
        self.plan=nn.Sequential(nn.Linear(5*D+27,40),nn.Tanh(),nn.Linear(40,1))
        self.none=nn.Sequential(nn.Linear(2*D,D),nn.Tanh(),nn.Linear(D,1))
        self.aux_source=nn.Linear(D,12+N_SCALE)
        self.aux_query=nn.Linear(D,12+N_SCALE)

    def encode(self,z):
        chars=z.ne(0)
        valid=chars.any(-1)
        pos=torch.arange(z.shape[-1],device=z.device)
        t=self.emb(z)*(1+.25*self.char_pos(pos).tanh())
        h=(t.sum(-2)/chars.sum(-1,keepdim=True).clamp_min(1)).transpose(1,2)
        for conv in self.conv:
            h=(h+.5*F.gelu(conv(h)))*valid[:,None]
        return self.norm(h.transpose(1,2))*valid[:,:,None],valid

    @staticmethod
    def pool(h,span,weight):
        z=F.pad((h*weight[:,:,None]).cumsum(1),(0,0,1,0))
        w=F.pad(weight.cumsum(1),(1,0))
        a,b=span.unbind(-1)
        i=torch.arange(len(z),device=z.device)[:,None]
        return (z[i,b]-z[i,a])/(w[i,b]-w[i,a]).clamp_min(1e-4).unsqueeze(-1)

    def forward(self,b,*,include_aux=True,detach_aux=False):
        h,valid=self.encode(b["story"])
        q,qlive=self.encode(b["query"])
        query=q.sum(1)/qlive.sum(1,keepdim=True).clamp_min(1)
        n=valid.sum(1,keepdim=True).clamp_min(1)
        base_span=b["span"]
        a,z=base_span.unbind(-1)
        padded=torch.stack(((a-3).clamp_min(0),torch.minimum(z+3,n)),dim=-1)
        weights=(torch.einsum("bld,bd->bl",h,self.read(query))/(D**.5)).clamp(-4,4).exp()
        exact=self.pool(h,base_span,weights)
        hood=self.pool(h,padded,weights)
        quantity=(exact+hood)*.5
        op,l,r,um,ud=b["plans"].unbind(-1)
        i=torch.arange(len(query),device=query.device)[:,None]
        left,right=quantity[i,l],quantity[i,r]
        qx=query[:,None].expand_as(left)
        a0,a1=a[i,l],a[i,r]
        pos=torch.stack((a0/n,a1/n,(a1-a0)/n),-1)
        logits=self.plan(torch.cat((left,right,qx,left*qx,right*qx,self.operator(op),
                                   self.unit(um),self.unit(ud),pos),dim=-1)).squeeze(-1)
        logits=logits.masked_fill(~b["valid"],-1e4)
        mean=h.sum(1)/n
        logits=torch.cat((logits,self.none(torch.cat((mean,query),dim=-1))),-1)
        if not include_aux:
            return logits,None
        unit_span=self.pool(h,base_span,torch.ones_like(weights))
        if detach_aux:
            unit_span,query=unit_span.detach(),query.detach()
        return logits,(self.aux_source(unit_span),self.aux_query(query))


def _ce(z,y):
    used=y.ne(-100)
    if not bool(used.any()):
        return z.sum()*0
    return F.cross_entropy(z[used],y[used])


def _unit_loss(z,dim,scale):
    return _ce(z[...,:12].reshape(*scale.shape,4,3),dim),_ce(z[...,12:],scale)


def objective(model,b,arm):
    logits,(source,target)=model(b,detach_aux=arm=="detached")
    task=F.cross_entropy(logits,b["gold"])
    sd,ss=_unit_loss(source,b["source_dim"],b["source_scale"])
    td,ts=_unit_loss(target,b["target_dim"],b["target_scale"])
    return task+AUX_WEIGHT*(sd+ss+td+ts)*.25,(task,sd,ss,td,ts),logits


def load_linker(path):
    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid unit-program checkpoint")
    model=UnitProgramLinker()
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    """Scores and chosen plan from public inputs only; no exact executor here."""
    z=encode_row(row)
    logits,_=model(collate([z]),include_aux=False)
    values=logits[0,:len(z["plans"])].tolist()
    none=float(logits[0,-1])
    ranked=values+[none]
    i=max(range(len(ranked)),key=ranked.__getitem__)
    pred=None if i==len(values) else z["programs"][i]
    return dict(prediction=pred,none_score=none,
                scores=[dict(program=p,score=v) for p,v in zip(z["programs"],values,strict=True)])


def _hash(x):
    return sha256(x).hexdigest()


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    raw=training_rows(a.seed,count=a.parents,split="train")
    rows=[encode_row(r,supervised=True) for r in raw]
    batch_size=12
    def sample(step):
        return np.random.default_rng(np.random.SeedSequence([23147,a.seed,step])).integers(0,len(rows),batch_size)
    steps_sha=sha256()
    for j in range(1,a.steps+1):
        steps_sha.update(sample(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=UnitProgramLinker()
    main=[p for k,p in model.named_parameters() if not k.startswith("aux_")]
    aux=[p for k,p in model.named_parameters() if k.startswith("aux_")]
    coverage=dict(train_rows=len(rows),supported=sum(r["gold"]>=0 for r in rows),train_parents=a.parents,
                  candidate_plans=sum(len(r["plans"]) for r in rows),
                  source_labels=sum(sc!=-100 for r in rows for _,sc in r["source_units"]),
                  target_labels=sum(r["target_unit"][1]!=-100 for r in rows))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,lr=.004,
             weight_decay=.01,batch_size=batch_size,aux_weight=AUX_WEIGHT,coverage=coverage,
             data_sha256=_hash(_json(raw)),code_sha256=_hash(Path(__file__).read_bytes()),
             generator_sha256=_hash(Path(__file__).with_name("vm_unit_program_training_data.py").read_bytes()),
             candidate_contract_sha256=_hash(Path(__file__).with_name("neural_unit_program_contract.py").read_bytes()),
             scope_sha256=_hash(Path(__file__).with_name("audit_neural_unit_program_preflight.py").read_bytes()),
             encoded_input_sha256=_hash(_json([[r[k] for k in ("story","query","spans","plans")] for r in rows])),
             fit_order_sha256=steps_sha.hexdigest(),
             initialization_sha256=_hash(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())),
             parameters=sum(v.numel() for v in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed unit-program fit contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,history=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,history=0,[]
    previous_cpu=sum(z["segment_cpu"] for z in history)
    previous_wall=sum(z["segment_wall"] for z in history)
    marker_cpu,marker_wall=cpu,wall
    model.train()
    for j in range(old+1,a.steps+1):
        b=collate([rows[i] for i in sample(j)])
        loss,parts,logits=objective(model,b,a.arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(main,1.)
        nn.utils.clip_grad_norm_(aux,1.)
        opt.step()
        if j%75==0 or j==a.steps:
            c,w=process_time(),perf_counter()
            history.append(dict(step=j,losses=[float(x.detach()) for x in parts],
                                correct=int((logits.argmax(-1)==b["gold"]).sum()),count=len(logits),
                                segment_cpu=c-marker_cpu,segment_wall=w-marker_wall))
            save(cp,dict(step=j,contract=cfg,history=history,model=model.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            marker_cpu,marker_wall=c,w
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    result=dict(config=cfg,results=coverage,steps=a.steps,starting_step=old,history=history,
                weights_sha256=_hash(p.read_bytes()),cpu_seconds=previous_cpu+process_time()-cpu,
                wall_seconds=previous_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",choices=(37,83),type=int,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--parents",type=int,default=96)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650 or not 8<=a.parents<=300:
        p.error("bounded generated training preset")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
