"""Matched ordered-role neural unit planner, with a shared static type mask."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_neural_unit_program_preflight import dimension_scoped_targets
from exact_units import spec
from learned_arithmetic_chain import save
from neural_unit_program_contract import OPS, candidate_programs, identity, public_candidates
from portable_optimizer import public_model
from train_neural_unit_program_linker import (
    ATOMS, CHARS, D, N_SCALE, SCALES, UnitProgramLinker, _token_span, _tokens, _unit_atoms, collate as _collate,
)
from vm_unit_program_training_data import training_rows


SCHEMA="vm-unit-ordered-linker-v2"
ARMS=("aligned","permuted")
BATCH=12


def typed_programs(row):
    """Mask by physically present known units, types and a nonzero divisor."""
    sources=public_candidates(row)
    targets=dimension_scoped_targets(row,sources)
    uv={u:spec(u)[0] for u in targets}
    out=[]
    for p in candidate_programs(row,targets):
        op,left,right,u=identity(p)
        l,r=(sources[k]["quantity"] for k in (left,right))
        if l is None or r is None:
            continue
        if op in "+-":
            if l.dim!=r.dim:
                continue
            d=l.dim
        elif op=="*":
            d=tuple(a+b for a,b in zip(l.dim,r.dim,strict=True))
        else:
            if r.value==0:
                continue
            d=tuple(a-b for a,b in zip(l.dim,r.dim,strict=True))
        if d==uv[u]:
            out.append(dict(op=op,left_id=left,right_id=right,unit=u))
    return out


def _clause(raw,start,end):
    boundary={0,len(raw)}
    for i,w in enumerate(raw):
        t=w.group()
        # A decimal point or numeric delimiter isn't a sentence boundary.
        if t=="." and 0<i<len(raw)-1 and raw[i-1].group().isdigit() and raw[i+1].group().isdigit():
            continue
        if t in (".","!","?",";",":"):
            boundary.add(i+1)
    lo=max(i for i in boundary if i<=start)
    hi=min(i for i in boundary if i>=end)
    return max(lo,start-24),min(hi,end+24)


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _hash(b):
    return sha256(b).hexdigest()


def encode_row(row,*,supervised=False):
    sources=public_candidates(row)
    ix={k:i for i,k in enumerate(sources)}
    steps,story=_tokens(row["story"],320)
    _,query=_tokens(row["query"],128)
    spans=[_token_span(steps,*sources[x]["span"]) for x in sources]
    clauses=[_clause(steps,*span) for span in spans]
    scales=[0 if v["unit"] is None else 1+SCALES[spec(v["unit"])[1]] for v in sources.values()]
    programs=typed_programs(row)
    plans=[(OPS.index(p["op"]),ix[p["left_id"]],ix[p["right_id"]],*_unit_atoms(p["unit"])) for p in programs]
    # Control bit fixed before fitting from unlabeled input bytes. Use a
    # hidden per-row permutation, not a global swap a learner could invert.
    swap=(sha256(b"unit-role-v2\0"+_json([row["story"],row["query"]])).digest()[0]&1)
    out=dict(story=story,query=query,spans=spans,plans=plans,programs=programs,
             clauses=clauses,scales=scales,swap=swap)
    if supervised:
        if "program" not in row:
            raise ValueError("missing unit-plan label")
        gold=identity(row["program"])
        k=[j for j,p in enumerate(programs) if identity(p)==gold]
        if gold is not None and len(k)!=1:
            raise ValueError("supported unit-plan label failed static admission")
        # The reused collator carries optional aux fields; no labels enter
        # forward. Only main categorical plan/none loss is fitted here.
        out.update(gold=k[0] if k else -1,source_units=[],target_unit=((-100,)*4,-100))
    return out


def collate(rows):
    b=_collate(rows)
    clauses=np.zeros(tuple(b["span"].shape),dtype=np.int64)
    scales=np.zeros(tuple(b["span"].shape[:2]),dtype=np.int64)
    for i,row in enumerate(rows):
        clauses[i,:len(row["clauses"])]=row["clauses"]
        scales[i,:len(row["scales"])]=row["scales"]
    b.update(clauses=torch.from_numpy(clauses),scales=torch.from_numpy(scales),
             swap=torch.tensor([z["swap"] for z in rows],dtype=torch.bool))
    return b


class UnitOrderedLinker(nn.Module):
    """Shared plan model with separable, directed role-attention evidence."""
    encode=UnitProgramLinker.encode
    pool=staticmethod(UnitProgramLinker.pool)

    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown ordered-role arm")
        self.arm=arm
        self.emb=nn.Embedding(257,D,padding_idx=0)
        self.char_pos=nn.Embedding(CHARS,D)
        self.conv=nn.ModuleList(nn.Conv1d(D,D,5,padding=2*d,dilation=d) for d in (1,2))
        self.norm=nn.LayerNorm(D)
        self.scale=nn.Embedding(N_SCALE+1,8,padding_idx=0)
        self.source=nn.Sequential(nn.Linear(D*2+8,D),nn.GELU(),nn.Linear(D,D))
        self.role_read=nn.Linear(D,D,bias=False)
        self.role=nn.Sequential(nn.Linear(D*3,D),nn.Tanh(),nn.Linear(D,1))
        self.operator=nn.Embedding(len(OPS),8)
        self.unit=nn.Embedding(len(ATOMS)+1,8,padding_idx=0)
        self.base=nn.Sequential(nn.Linear(D*4+27,40),nn.GELU(),nn.Linear(40,1))
        self.dir_query=nn.Linear(D+8,D,bias=False)
        self.role_gate=nn.Linear(D+8,1)
        self.none=nn.Sequential(nn.Linear(2*D,D),nn.Tanh(),nn.Linear(D,1))

    def forward(self,b):
        text,live=self.encode(b["story"])
        q,qlive=self.encode(b["query"])
        count=live.sum(1,keepdim=True).clamp_min(1)
        qcount=qlive.sum(1,keepdim=True).clamp_min(1)
        query=q.sum(1)/qcount
        ph=self.pool(text,b["span"],live.to(text.dtype))
        clause=self.pool(text,b["clauses"],live.to(text.dtype))
        source=self.source(torch.cat((ph,clause,self.scale(b["scales"])),dim=-1))
        similarity=torch.einsum("bqd,btd->bqt",self.role_read(source),q)/(D**.5)
        t=torch.arange(q.shape[1],device=q.device).view(1,1,-1)/((qcount[:,None]-1).clamp_min(1))
        # Same content similarities, but left/right favor different query
        # order. An equal marginal control swaps them after feature creation.
        def anchor(bias):
            attn=(similarity+bias).masked_fill(~qlive[:,None],-1e4).softmax(dim=-1)
            z=attn@q
            return self.role(torch.cat((source,z,source*z),dim=-1)).squeeze(-1)
        early,late=anchor(1-2*t),anchor(2*t-1)
        if self.arm=="permuted":
            swap=b["swap"][:,None]
            early,late=torch.where(swap,late,early),torch.where(swap,early,late)
        op,l,r,un,ud=b["plans"].unbind(-1)
        bid=torch.arange(len(q),device=q.device)[:,None]
        a,c=source[bid,l],source[bid,r]
        left_pos,right_pos=(b["span"][bid,k,0]/count for k in (l,r))
        # Commutative score deliberately never depends on orientation.
        pos=torch.stack((torch.minimum(left_pos,right_pos),torch.maximum(left_pos,right_pos),
                         (left_pos-right_pos).abs()),dim=-1)
        qx=query[:,None].expand_as(a)
        opx=self.operator(op)
        main=torch.cat((a+c,(a-c).abs(),a*c,qx,opx,self.unit(un),self.unit(ud),pos),dim=-1)
        score=self.base(main).squeeze(-1)
        # A strong common ordered baseline remains possible through directed
        # source-clause cues. The only randomized contribution is alignment.
        control=torch.cat((qx,opx),dim=-1)
        base_dir=((a-c)*self.dir_query(control)).sum(-1)/(D**.5)
        role_dir=(early[bid,l]+late[bid,r])-(early[bid,r]+late[bid,l])
        direction=base_dir+self.role_gate(control).squeeze(-1).tanh()*role_dir
        score=score+torch.where((op==1)|(op==3),direction,0.)
        score=score.masked_fill(~b["valid"],-1e4)
        return torch.cat((score,self.none(torch.cat((text.sum(1)/count,query),dim=-1))),dim=-1)


def load_linker(path):
    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("expected ordered unit linker")
    model=UnitOrderedLinker(cfg["arm"])
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    z=encode_row(row)
    logits=model(collate([z]))[0]
    values=logits[:len(z["plans"])].tolist()
    none=float(logits[-1])
    candidates=values+[none]
    i=max(range(len(candidates)),key=candidates.__getitem__)
    pred=None if i==len(values) else z["programs"][i]
    return dict(prediction=pred,none_score=none,scores=[
        dict(program=p,score=v) for p,v in zip(z["programs"],values,strict=True)])


def _paired_groups(rows,namespace,count):
    groups={}
    ids=set()
    for r in rows:
        parent=r["parent"]
        if not parent.startswith(namespace) or r["id"] in ids:
            raise ValueError("mixed corpus reused a source ID or split")
        groups.setdefault(parent,[]).append(r)
        ids.add(r["id"])
    if (len(groups)!=count or any(len(g)!=2 or g[0]["family"]!=g[1]["family"] for g in groups.values())):
        raise ValueError("mixed corpus did not keep both siblings")
    return tuple(groups.values())


def _corpus(a):
    original="vm_unit_program_training_data.py"
    variation="vm_unit_program_domain_variation.py"
    if a.dataset=="original":
        return training_rows(a.seed,count=a.parents,split="train"),original
    from vm_unit_program_domain_variation import variation_rows
    if a.dataset=="variation":
        return variation_rows(a.seed,count=a.parents,split="train"),variation
    if a.dataset!="mixture" or a.parents!=96:
        raise ValueError("mixture preset is exactly 96 training parents")
    half=a.parents//2
    og=training_rows(a.seed,count=half,split="train")
    vg=variation_rows(a.seed,count=half,split="train")
    left=_paired_groups(og,"unit-program-train-",half)
    right=_paired_groups(vg,"unit-variation-train-",half)
    for side in (left,right):
        families=Counter(pair[0]["family"] for pair in side)
        if len(families)!=8 or set(families.values())!={half//8}:
            raise ValueError("mixed corpus not family-stratified")
    fingerprints=lambda rows:{(r["story"],r["query"]) for r in rows}
    if not fingerprints(og).isdisjoint(fingerprints(vg)):
        raise ValueError("mixed training sources overlap")
    # Parent blocks remain contiguous. Alternate source domains deterministically.
    mixed=[row for pair in zip(left,right,strict=True) for block in pair for row in block]
    return mixed,(original,variation)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    raw,gen=_corpus(a)
    if len({r["parent"] for r in raw})!=a.parents:
        raise ValueError("unmatched parent budget")
    rows=[encode_row(r,supervised=True) for r in raw]
    def draw(j):
        return np.random.default_rng(np.random.SeedSequence([994607,a.seed,j])).integers(0,len(rows),BATCH)
    order=sha256()
    for j in range(1,a.steps+1):
        order.update(draw(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=UnitOrderedLinker(a.arm)
    census=dict(rows=len(rows),parents=a.parents,supported=sum(r["gold"]>=0 for r in rows),
                mask_programs=sum(len(r["plans"]) for r in rows),swap_rows=sum(r["swap"] for r in rows))
    if a.dataset=="mixture":
        census["mixture_parent_counts"]=dict(original=48,variation=48)
        census["mixture_parents_per_family"]=6
    generators=(gen,) if isinstance(gen,str) else gen
    cfg=dict(schema=SCHEMA,arm=a.arm,dataset=a.dataset,steps=a.steps,seed=a.seed,threads=a.threads,
             lr=.004,weight_decay=.01,batch_size=BATCH,coverage=census,data_sha256=_hash(_json(raw)),
             input_sha256=_hash(_json([[r[k] for k in ("story","query","spans","clauses","scales","plans","swap")]
                                      for r in rows])),fit_order_sha256=order.hexdigest(),
             initial_sha256=_hash(b"".join(x.detach().numpy().tobytes() for x in model.state_dict().values())),
             sources={f:_hash(Path(__file__).with_name(f).read_bytes()) for f in (Path(__file__).name,*generators,
                    "neural_unit_program_contract.py","train_neural_unit_program_linker.py",
                    "audit_neural_unit_program_preflight.py","exact_units.py")},
             parameters=sum(x.numel() for x in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("ordered unit resume differs")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if cp.exists():
            raise FileExistsError(cp)
        old,h=0,[]
    previous_cpu=sum(x["segment_cpu"] for x in h)
    previous_wall=sum(x["segment_wall"] for x in h)
    begin_cpu,begin_wall=cpu,wall
    model.train()
    for j in range(old+1,a.steps+1):
        b=collate([rows[k] for k in draw(j)])
        score=model(b)
        loss=F.cross_entropy(score,b["gold"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%75==0 or j==a.steps:
            cc,ww=process_time(),perf_counter()
            h.append(dict(step=j,loss=float(loss.detach()),correct=int((score.argmax(-1)==b["gold"]).sum()),
                          count=len(score),segment_cpu=cc-begin_cpu,segment_wall=ww-begin_wall))
            save(cp,dict(step=j,contract=cfg,model=model.state_dict(),optimizer=opt.state_dict(),history=h))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            begin_cpu,begin_wall=cc,ww
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=cfg,results=census,steps=a.steps,starting_step=old,history=h,
                weights_sha256=_hash(w.read_bytes()),cpu_seconds=previous_cpu+process_time()-cpu,
                wall_seconds=previous_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--dataset",choices=("original","variation","mixture"),default="variation")
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--parents",type=int,default=96)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650 or not 8<=a.parents<=300:p.error("bounded local training only")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
