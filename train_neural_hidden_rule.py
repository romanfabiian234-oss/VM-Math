"""Learn a direct query answer or refusal from a set of example input/output pairs."""

import argparse
from collections import Counter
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
from portable_optimizer import public_model


SCHEMA="vm-hidden-rule-direct-inference-v1"
ARMS=("full","shuffled")
INPUT_BOUND=31
VALUES=tuple(range(-7,8))
NONE=len(VALUES)
D=32
HEADS=4
BATCH=40


def _integer(v):
    return isinstance(v,(int,np.integer)) and not isinstance(v,(bool,np.bool_))


def _triple(x):
    if (not isinstance(x,(list,tuple,np.ndarray)) or len(x)!=3
            or any(not _integer(v) or not -INPUT_BOUND<=v<=INPUT_BOUND for v in x)):
        raise ValueError("expected a bounded triple of visible scalar inputs")
    return tuple(map(int,x))


def encode_row(row,*,supervised=False):
    """Only use visible demonstrations and query outside the training path."""
    demonstrations=row["demos"]
    if not isinstance(demonstrations,(tuple,list)) or not 4<=len(demonstrations)<=7:
        raise ValueError("expected four to seven demonstrations")
    demos=[]
    for item in demonstrations:
        if (not isinstance(item,(tuple,list)) or len(item)!=2
                or not _integer(item[1]) or int(item[1]) not in VALUES):
            raise ValueError("invalid demonstration")
        demos.append((_triple(item[0]),int(item[1])))
    query=_triple(row["query"])
    if not supervised:
        return demos,query
    if "answer" not in row:
        raise ValueError("training answer missing")
    y=row["answer"]
    if y is None:
        answer=NONE
    elif _integer(y) and int(y) in VALUES:
        answer=VALUES.index(int(y))
    else:
        raise ValueError("invalid hidden-rule training label")
    return demos,query,answer


def collate(rows):
    m=max(len(r[0]) for r in rows)
    b=len(rows)
    demo=np.zeros((b,m,3),dtype=np.int64)
    outputs=np.zeros((b,m),dtype=np.int64)
    valid=np.zeros((b,m),dtype=bool)
    query=np.zeros((b,3),dtype=np.int64)
    answer=np.full(b,-100,dtype=np.int64)
    for j,r in enumerate(rows):
        demos,q=r[:2]
        for k,(x,y) in enumerate(demos):
            demo[j,k]=x;outputs[j,k]=y;valid[j,k]=True
        query[j]=q
        if len(r)>2:
            answer[j]=r[2]
    return tuple(torch.from_numpy(z) for z in (demo,outputs,valid,query,answer))


class HiddenRuleModel(nn.Module):
    """Small permutation-equivariant demonstration set, no program vocabulary."""
    def __init__(self):
        super().__init__()
        self.number=nn.Sequential(nn.Linear(9,16),nn.Tanh(),nn.Linear(16,16))
        self.inputs=nn.Sequential(nn.Linear(3*16,D),nn.Tanh(),nn.Linear(D,D))
        self.token=nn.Sequential(nn.Linear(D+16,D),nn.Tanh(),nn.Linear(D,D))
        self.k=nn.Linear(D,D,bias=False)
        self.q=nn.Linear(D,D,bias=False)
        self.v=nn.Linear(D,D,bias=False)
        self.norm=nn.LayerNorm(D)
        self.cross=nn.Sequential(nn.Linear(4*D,D*2),nn.Tanh(),nn.Linear(D*2,D))
        self.query_weight=nn.Linear(D,HEADS)
        self.read=nn.Sequential(nn.Linear(D*(HEADS+3)+1,D*2),nn.Tanh(),nn.Linear(D*2,NONE+1))

    def _number(self,x):
        z=x.to(self.number[0].weight.dtype)/8
        b=torch.arange(4,-1,-1,device=x.device)
        bits=((x.abs()[...,None]>>b)&1).to(z.dtype)
        f=torch.cat((z[...,None],z.abs()[...,None],(x<0)[...,None].to(z.dtype),
                     (x==0)[...,None].to(z.dtype),bits),dim=-1)
        return self.number(f)

    def forward(self,demos,outputs,valid,query):
        q=self.inputs(self._number(query).flatten(-2))
        source=self.inputs(self._number(demos).flatten(-2))
        tokens=self.token(torch.cat((source,self._number(outputs)),dim=-1))
        affinity=(self.q(tokens)@self.k(tokens).transpose(-1,-2))/(D**.5)
        alt=affinity.masked_fill(~valid[:,None],-1e4).softmax(-1)@self.v(tokens)
        context=self.norm(tokens+alt)
        each=q[:,None].expand_as(context)
        rel=self.cross(torch.cat((context,each,context*each,context-each),dim=-1))
        w=self.query_weight(rel).transpose(1,2).masked_fill(~valid[:,None],-1e4).softmax(-1)
        pooled=(w@rel).flatten(1)
        count=valid.sum(-1,keepdim=True).clamp_min(1)
        mean=(rel*valid[:,:,None]).sum(1)/count
        peak=rel.masked_fill(~valid[:,:,None],-1e4).amax(1)
        return self.read(torch.cat((q,pooled,mean,peak,count.to(q.dtype)/7),dim=-1))


def load_model(path):
    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid hidden rule checkpoint")
    model=HiddenRuleModel()
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,public):
    """Ordered logits for -7..7, then abstention; higher means preferred."""
    b=collate([encode_row(public)])
    dev=model.number[0].weight.device
    z=model(*(v.to(dev) for v in b[:-1]))[0]
    j=int(z.argmax())
    return dict(prediction=None if j==NONE else VALUES[j],scores=z.tolist())


def predict(model,public):
    return score_row(model,public)["prediction"]


def _shuffle_map(raw,rows,seed):
    groups={}
    for i,r in enumerate(raw):
        status=r.get("status")
        if not isinstance(status,str) or not status or type(r.get("parent")) not in (int,str):
            raise ValueError("missing TRAIN source/status grouping")
        groups.setdefault((len(rows[i][0]),status),[]).append(i)
    rng=np.random.default_rng(np.random.SeedSequence([500773,seed]))
    mapping=np.full(len(raw),-1,dtype=np.int64)
    counts={}
    for group,indices in sorted(groups.items()):
        n=len(indices)
        counts[f"{group[0]}:{group[1]}"]=n
        chosen=None
        # Try a deterministic seeded rotation of the group. It is a
        # bijection, never a new combination of input/output rows.
        for _ in range(12):
            ix=rng.permutation(indices).tolist()
            for k in rng.permutation(np.arange(1,n)):
                rolled=ix[k:]+ix[:k]
                if all(raw[i]["parent"]!=raw[j]["parent"] and rows[i][0]!=rows[j][0]
                       for i,j in zip(ix,rolled,strict=True)):
                    chosen=(ix,rolled)
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError(f"cannot derange matched TRAIN demonstration group {group!r}/{n}")
        a,b=chosen
        mapping[a]=b
    if sorted(mapping.tolist())!=list(range(len(raw))):
        raise ValueError("demonstration control not bijective")
    return mapping,counts


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def fit(a):
    from vm_hidden_rule_induction_data import training_rows

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=training_rows(a.seed,parents=a.parents)
    if len({r["parent"] for r in raw})!=a.parents or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("unexpected hidden-rule training source inventory")
    original=[encode_row(r,supervised=True) for r in raw]
    swap,groups=_shuffle_map(raw,original,a.seed)
    ids=range(len(original)) if a.arm=="full" else swap
    rows=[(original[k][0],r[1],r[2]) for k,r in zip(ids,original,strict=True)]

    def draw(j):
        return np.random.default_rng(np.random.SeedSequence([732337,a.seed,j])).integers(0,len(rows),BATCH)
    order=sha256()
    for j in range(1,a.steps+1):
        order.update(draw(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=HiddenRuleModel()
    coverage=dict(rows=len(rows),parents=a.parents,group_counts=groups,
                  abstain=sum(r[2]==NONE for r in rows),
                  label_counts={str(k):v for k,v in Counter(r[2] for r in rows).items()},
                  matched_packet_swaps=len(rows) if a.arm=="shuffled" else 0)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             lr=.003,weight_decay=.01,batch_size=BATCH,coverage=coverage,values=list(VALUES),
             data_sha256=_sha(_json(raw)),targets_sha256=_sha(_json([(r[1],r[2]) for r in rows])),
             packet_map_sha256=_sha(swap.astype("<i8",copy=False).tobytes()),
             input_sha256=_sha(_json([r[:2] for r in rows])),order_sha256=order.hexdigest(),
             code_sha256=_sha(Path(__file__).read_bytes()),
             generator_sha256=_sha(Path(__file__).with_name("vm_hidden_rule_induction_data.py").read_bytes()),
             initial_sha256=_sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())),
             parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    if a.resume:
        z=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed hidden-rule fit contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        old,h=0,[]
    prior_c=sum(v["segment_cpu"] for v in h)
    prior_w=sum(v["segment_wall"] for v in h)
    c0,w0=c,w
    for j in range(old+1,a.steps+1):
        b=collate([rows[i] for i in draw(j)])
        score=model(*b[:-1])
        loss=F.cross_entropy(score,b[-1])
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%75==0 or j==a.steps:
            now_c,now_w=process_time(),perf_counter()
            hit=score.argmax(-1)==b[-1]
            accept=b[-1]!=NONE
            h.append(dict(step=j,loss=float(loss.detach()),exact=int(hit.sum()),total=len(hit),
                          value_exact=int((hit&accept).sum()),value_rows=int(accept.sum()),
                          abstain_exact=int((hit&~accept).sum()),abstain_rows=int((~accept).sum()),
                          segment_cpu=now_c-c0,segment_wall=now_w-w0))
            save(checkpoint,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),history=h,contract=cfg))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            c0,w0=now_c,now_w
    weight=a.out/"weights.npz"
    with weight.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    weight.with_suffix(".tmp").replace(weight)
    out=dict(config=cfg,results=coverage,steps=a.steps,starting_step=old,history=h,
             weights_sha256=_sha(weight.read_bytes()),cpu_seconds=prior_c+process_time()-c,
             wall_seconds=prior_w+perf_counter()-w,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    p=a.out/"result.tmp"
    p.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    p.replace(a.out/"result.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--parents",type=int,default=256)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 8<=a.parents<=400 or not 1<=a.steps<=450:
        p.error("bounded hidden-rule TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
