"""Proposal-only learned operator ranker; never verifies or prunes assignments."""
import argparse
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experimental_neural_radical_interval import pack_bound
from learned_arithmetic_chain import save
from portable_optimizer import public_model


SCHEMA="vm-masked-polynomial-ranker-v1"
OPS="+-*"
TOKEN=re.compile(r"@[0-4]|[0-9]+|x|[()+*\-]",re.ASCII)
MAX_NODES=63
MAX_SLOTS=5
MAX_OBS=16
OBS_WIDTH=24
PAIR_INDEX=tuple(combinations(range(MAX_SLOTS),2))
NFEAT=13


def parse_rank_skeleton(skeleton):
    """Bounded typed postorder; no arithmetic, evaluation, or answer labels."""
    if not isinstance(skeleton,str) or not skeleton.isascii() or not 1<=len(skeleton)<=660:
        raise ValueError("ranker_skeleton_bound")
    ts=TOKEN.findall(skeleton)
    if "".join(ts)!="".join(skeleton.split()):
        raise ValueError("ranker_skeleton_tokens")
    nodes=[];pos=0;slots={}
    def take():
        nonlocal pos
        if pos>=len(ts):
            raise ValueError("ranker_skeleton_incomplete")
        s=ts[pos];pos+=1
        return s
    def add(row):
        if len(nodes)>=MAX_NODES:
            raise ValueError("ranker_node_bound")
        nodes.append(row)
        return len(nodes)-1
    def atom(depth):
        if depth>18:
            raise ValueError("ranker_depth_bound")
        s=take()
        if s=="x":
            return add((0,0,-1,-1))
        if s.isdigit() and len(s)<=2 and str(int(s))==s and int(s)<=30:
            return add((1,int(s),-1,-1))
        if s!="(":
            raise ValueError("ranker_expected_atom")
        left=atom(depth+1)
        op=take()
        if op not in OPS and not op.startswith("@"):
            raise ValueError("ranker_operator")
        right=atom(depth+1)
        if take()!=")":
            raise ValueError("ranker_close")
        if op.startswith("@"):
            marker=int(op[1])
            if marker in slots:
                raise ValueError("ranker_duplicate_slot")
            j=add((2,marker,left,right));slots[marker]=j
            return j
        return add((3+OPS.index(op),0,left,right))
    atom(0)
    n=len(slots)
    if pos!=len(ts) or not 2<=n<=MAX_SLOTS or set(slots)!=set(range(n)):
        raise ValueError("ranker_mask_inventory")
    return nodes,tuple(slots[i] for i in range(n))


def prepare(skeleton,choices,observations,answers=None):
    nodes,slots=parse_rank_skeleton(skeleton)
    if (not isinstance(choices,(tuple,list)) or not 1<=len(choices)<=3
            or any(type(x) is not str or len(x)!=1 or x not in OPS for x in choices)
            or len(set(choices))!=len(choices)):
        raise ValueError("ranker_choices")
    if not isinstance(observations,(tuple,list)) or not 1<=len(observations)<=MAX_OBS:
        raise ValueError("ranker_observation_bound")
    z=[]
    for r in observations:
        if not isinstance(r,dict) or set(r)!={"x","y"}:
            raise ValueError("ranker_observation_schema")
        x,y=(pack_bound(r[k],OBS_WIDTH) for k in ("x","y"))
        if x is None or y is None:
            raise ValueError("ranker_observation_literal")
        z.append(np.concatenate((np.asarray((x[0],y[0]),dtype=np.float32),*x[1:],*y[1:])))
    candidates=tuple(product(tuple(OPS.index(v) for v in choices),repeat=len(slots)))
    gold=None
    if answers is not None:
        if not isinstance(answers,(list,tuple)):
            raise ValueError("ranker_training_labels")
        gold=set()
        for row in answers:
            if not isinstance(row,(tuple,list)) or len(row)!=len(slots) or any(x not in choices for x in row):
                raise ValueError("ranker_invalid_training_vector")
            gold.add(tuple(OPS.index(v) for v in row))
    return nodes,slots,z,candidates,gold


def batch(rows):
    b=len(rows);n=max(len(r[0]) for r in rows);o=max(len(r[2]) for r in rows)
    c=max(len(r[3]) for r in rows)
    feats=np.zeros((b,n,NFEAT),dtype=np.float32)
    adjacency=np.full((b,n,3),-1,dtype=np.int64)
    live=np.zeros((b,n),dtype=bool)
    slots=np.full((b,MAX_SLOTS),-1,dtype=np.int64)
    obs=np.zeros((b,o,2+4*OBS_WIDTH),dtype=np.float32)
    obs_live=np.zeros((b,o),dtype=bool)
    entries=np.zeros((b,c,MAX_SLOTS),dtype=np.int64)
    legal=np.zeros((b,c),dtype=bool)
    positive=np.zeros((b,c),dtype=bool)
    for k,(nodes,idx,values,choices,gold) in enumerate(rows):
        live[k,:len(nodes)]=True
        slots[k,:len(idx)]=idx
        for j,(kind,arg,l,r) in enumerate(nodes):
            feats[k,j,kind]=1
            if kind==1:
                feats[k,j,6:11]=[(arg>>z)&1 for z in range(4,-1,-1)]
            if l>=0:
                adjacency[k,j,0:2]=(l,r)
                adjacency[k,l,2]=j;adjacency[k,r,2]=j
                feats[k,l,11]=1;feats[k,r,12]=1
        obs[k,:len(values)]=values
        obs_live[k,:len(values)]=True
        entries[k,:len(choices),:len(idx)]=choices
        legal[k,:len(choices)]=True
        if gold:
            positive[k,:len(choices)]=[x in gold for x in choices]
    return tuple(torch.from_numpy(x) for x in
                 (feats,adjacency,live,slots,obs,obs_live,entries,legal,positive))


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=nn.Linear(NFEAT,32)
        self.message=nn.Linear(4*32,32)
        self.norm=nn.LayerNorm(32)
        self.evidence=nn.Sequential(nn.Linear(2+4*OBS_WIDTH,64),nn.GELU(),nn.Linear(64,32))
        self.query=nn.Sequential(nn.Linear(32*5,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        self.unary=nn.Linear(32,3)
        self.pair=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,9))
        self.register_buffer("pair_l",torch.tensor([i for i,_ in PAIR_INDEX]),persistent=False)
        self.register_buffer("pair_r",torch.tensor([j for _,j in PAIR_INDEX]),persistent=False)

    @staticmethod
    def pool(x,mask):
        m=mask[...,None]
        return (x*m).sum(1)/m.sum(1).clamp_min(1),x.masked_fill(~m,-1e4).amax(1)

    def forward(self,feats,adjacency,live,slots,obs,obs_live,entries,legal):
        k=torch.arange(len(feats),device=feats.device)
        h=self.node(feats)
        for _ in range(2):
            peers=h[k[:,None,None],adjacency.clamp_min(0)]*adjacency.ge(0)[...,None]
            h=self.norm(h+torch.tanh(self.message(torch.cat((h,peers.flatten(-2)),-1))))
        obs_mean,obs_max=self.pool(self.evidence(obs),obs_live)
        graph_mean,_=self.pool(h,live)
        root=h[k,live.sum(1)-1]
        z=h[k[:,None],slots.clamp_min(0)]
        context=torch.cat((obs_mean,obs_max,graph_mean,root),1)
        q=self.query(torch.cat((z,context[:,None].expand(-1,MAX_SLOTS,-1)),2))
        active=slots.ge(0)
        table=self.unary(q)
        unary=table[:,None].expand(-1,entries.shape[1],-1,-1).gather(3,entries[...,None]).squeeze(-1)
        lhs,rhs=q[:,self.pair_l],q[:,self.pair_r]
        pair=self.pair(torch.cat((lhs,rhs),-1))
        code=3*entries[:,:,self.pair_l]+entries[:,:,self.pair_r]
        pairs=pair[:,None].expand(-1,entries.shape[1],-1,-1).gather(3,code[...,None]).squeeze(-1)
        v=(unary*active[:,None]).sum(2)+(pairs*(active[:,self.pair_l]&active[:,self.pair_r])[:,None]).sum(2)
        return v.masked_fill(~legal,-1e4)


def load_ranker(path):
    """Load one public proposal checkpoint; caller controls hash pinning."""
    values,metadata=public_model(Path(path))
    if (metadata.get("schema")!=SCHEMA or metadata.get("observation_bits")!=OBS_WIDTH
            or metadata.get("slot_bound")!=MAX_SLOTS):
        raise ValueError("ranker checkpoint schema")
    model=Ranker()
    model.load_state_dict(values)
    return model.eval(),metadata


@torch.inference_mode()
def rank_candidates(model,skeleton,choices,observations,*,limit=None):
    """Return a deterministic ranked list of legal vectors, not witnesses."""
    row=prepare(skeleton,choices,observations)
    if limit is not None and (type(limit) is not int or not 1<=limit<=3**MAX_SLOTS):
        raise ValueError("ranker_limit")
    scores=model(*batch([row])[:-1])[0]
    if not scores.isfinite().all():
        raise ValueError("ranker_nonfinite_scores")
    order=torch.argsort(scores,descending=True,stable=True).tolist()
    return [[OPS[i] for i in row[3][j]] for j in order[:limit]]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _exact_state(a,b):
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        return isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_exact_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(_exact_state(x,y) for x,y in zip(a,b,strict=True))
    return type(a) is type(b) and a==b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 200<=a.steps<=400:
        p.error("bounded 200–400 fit steps only")
    # This import is the only data source, and does not occur during inference.
    import vm_masked_polynomial_training_data as generated
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    t,cpu=perf_counter(),process_time()
    raw=generated.training_rows(a.seed)
    train=[prepare(r["skeleton"],r["choices"],r["observations"],r["answers"]) for r in raw if r["answers"]]
    if len(train)<128:
        p.error("insufficient generated positive assignments")
    model=Ranker()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"checkpoint.pt"
    contract=dict(schema=SCHEMA,seed=a.seed,steps=a.steps,threads=1,batch=16,
                  observation_bits=OBS_WIDTH,slot_bound=MAX_SLOTS,train_rows=len(raw),
                  ranked_train_rows=len(train),none_rows_ignored=len(raw)-len(train),
                  trainer_sha256=digest(Path(__file__)),generator_sha256=digest(Path(generated.__file__)),
                  training_sha256=sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                  parameters=sum(x.numel() for x in model.parameters()))
    history=[];ls=0.;wins=0;seen=0
    start_step=0
    if ck.exists()!=a.resume:
        p.error("checkpoint or explicit resume contract missing")
    if a.resume:
        saved=torch.load(ck,map_location="cpu",weights_only=True)
        if saved["contract"]!=contract or type(saved["step"]) is not int or not 1<=saved["step"]<=a.steps:
            p.error("ranker checkpoint contract differs")
        start_step=saved["step"]
        history=saved["history"]
        model.load_state_dict(saved["model"],strict=True)
        opt.load_state_dict(saved["optimizer"])
    for step in range(start_step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([46038,a.seed,step]))
        x=batch([train[i] for i in rng.integers(0,len(train),16)])
        score=model(*x[:-1])
        truth=x[-1]
        value=(score.logsumexp(1)-score.masked_fill(~truth,-1e4).logsumexp(1)).mean()
        opt.zero_grad(set_to_none=True);value.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        ls+=float(value.detach())
        wins+=int(truth.gather(1,score.argmax(1,keepdim=True)).sum())
        seen+=len(score)
        if step%40==0 or step==a.steps:
            history.append(dict(step=step,mean_loss=ls/(seen/16),top1_positive=wins,rows=seen))
            save(ck,dict(step=step,contract=contract,history=history,model=model.state_dict(),optimizer=opt.state_dict()))
            ls=0.;wins=0;seen=0
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    state=torch.load(ck,weights_only=True,map_location="cpu")
    public,info=load_ranker(w)
    if (state["step"]!=a.steps or info!=contract or state["contract"]!=contract
            or not _exact_state(state["model"],model.state_dict())
            or not _exact_state(public.state_dict(),model.state_dict())
            or not _exact_state(state["optimizer"],opt.state_dict())):
        raise ValueError("ranker readback mismatch")
    z=dict(config=contract,history=history,starting_step=start_step,checkpoint_readback_exact=True,weights_sha256=digest(w),
           checkpoint_sha256=digest(ck),cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-t,
           results=dict(fit_steps=a.steps,held_evaluation=False,ranking_labels_only=True))
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    print(json.dumps(z,sort_keys=True))


if __name__=="__main__":
    main()
