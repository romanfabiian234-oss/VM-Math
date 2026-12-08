"""Matched learned physical event–quantity edges with auxiliary span supervision."""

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


SCHEMA="vm-event-edge-linker-v1"
ARMS=("linked","detached")
DIM=32
MAX_STORY=1200
MAX_QUERY=320
MAX_CANDIDATES=192
AUX_WEIGHT=.35


def _text(s,cap):
    if not isinstance(s,str) or not s or not s.strip():
        raise ValueError("expected nonempty text")
    raw=s.encode("utf-8")
    if len(raw)>cap:
        raise ValueError("event-edge text exceeds byte bound")
    offs=[0]
    for ch in s:
        offs.append(offs[-1]+len(ch.encode("utf-8")))
    return [x+1 for x in raw],offs


def _span(span,offsets):
    if isinstance(span,dict):
        span=(span.get("start"),span.get("end"))
    if (not isinstance(span,(list,tuple)) or len(span)!=2 or any(type(x) is not int for x in span)
            or not 0<=span[0]<span[1]<len(offsets)):
        raise ValueError("invalid physical story span")
    return offsets[span[0]],offsets[span[1]]


def _candidates(raw,offsets):
    if not isinstance(raw,(tuple,list)) or len(raw)>32:
        raise ValueError("invalid source span inventory")
    ids=[]; spans=[]; seen=set()
    for item in raw:
        if not isinstance(item,dict) or type(item.get("id")) not in (str,int) or item["id"] in seen:
            raise ValueError("invalid or duplicate physical span ID")
        ids.append(item["id"])
        seen.add(item["id"])
        spans.append(_span(item,offsets))
    return ids,spans


def encode_row(row,*,supervised=False):
    """Encode public raw text/candidates; held labels never enter this path."""
    story,offsets=_text(row["story"],MAX_STORY)
    query,_=_text(row["query"],MAX_QUERY)
    eids,events=_candidates(row["events"],offsets)
    qids,quantities=_candidates(row.get("quantities",row.get("mentions")),offsets)
    eix={k:i for i,k in enumerate(eids)}
    qix={k:i for i,k in enumerate(qids)}

    def edge(value):
        if isinstance(value,dict):
            value=(value.get("event_id",value.get("event")),value.get(
                "quantity_id",value.get("mention_id",value.get("quantity",value.get("mention")))))
        if (not isinstance(value,(tuple,list)) or len(value)!=2
                or type(value[0]) not in (str,int) or type(value[1]) not in (str,int)
                or value[0] not in eix or value[1] not in qix):
            raise ValueError("invalid candidate edge binding")
        return eix[value[0]],qix[value[1]]

    raw=row.get("edges",[(a,b) for a in eids for b in qids])
    if not isinstance(raw,(list,tuple)) or len(raw)>MAX_CANDIDATES:
        raise ValueError("bounded event-edge candidate inventory")
    edges=[edge(x) for x in raw]
    if len(edges)!=len(set(edges)):
        raise ValueError("duplicate candidate edge")
    edge_ix={v:i for i,v in enumerate(edges)}
    out=dict(story=story,query=query,events=events,quantities=quantities,edges=edges,
             edge_ids=[(eids[e],qids[q]) for e,q in edges])
    if not supervised:
        return out

    if "gold_edge" in row:
        raw_gold=row["gold_edge"]
    elif "gold_event" in row and ("gold_mention" in row or "gold_quantity" in row):
        pair=(row["gold_event"],row.get("gold_mention",row.get("gold_quantity")))
        raw_gold=None if pair==(None,None) else pair
    else:
        raise ValueError("training row has no gold")
    g=None if raw_gold is None else edge(raw_gold)
    if g is not None and g not in edge_ix:
        raise ValueError("training gold unavailable in edge inventory")
    out["gold"]=-1 if g is None else edge_ix[g]
    raw_links=row.get("links",row.get("event_mention_edges",row.get("event_quantity_edges")))
    link_aux={}
    if raw_links is not None:
        if not isinstance(raw_links,(list,tuple)) or len(raw_links)>MAX_CANDIDATES:
            raise ValueError("invalid auxiliary link labels")
        for item in raw_links:
            a=edge(item)
            actor=time=None
            if isinstance(item,dict):
                if item.get("actor_span") is not None:
                    actor=_span(item["actor_span"],offsets)
                if item.get("time_span") is not None:
                    time=_span(item["time_span"],offsets)
            if a in edge_ix:
                k=edge_ix[a]
                if k in link_aux:
                    raise ValueError("duplicate training edge label")
                link_aux[k]=(actor,time)
    out["link_known"]=raw_links is not None
    out["links"]=link_aux
    return out


def collate(rows):
    b=len(rows)
    s=max(len(x["story"]) for x in rows)
    q=max(len(x["query"]) for x in rows)
    e=max(1,max(len(x["events"]) for x in rows))
    n=max(1,max(len(x["quantities"]) for x in rows))
    k=max(1,max(len(x["edges"]) for x in rows))
    story=np.zeros((b,s),dtype=np.int64)
    query=np.zeros((b,q),dtype=np.int64)
    ep=np.zeros((b,e,2),dtype=np.int64)
    np0=np.zeros((b,n,2),dtype=np.int64)
    edges=np.zeros((b,k,2),dtype=np.int64)
    valid=np.zeros((b,k),dtype=bool)
    gold=np.full(b,-1,dtype=np.int64)
    known=np.zeros((b,k),dtype=bool)
    linked=np.zeros((b,k),dtype=bool)
    indexes=[]; actors=[]; times=[]
    for i,x in enumerate(rows):
        story[i,:len(x["story"])]=x["story"]
        query[i,:len(x["query"])]=x["query"]
        for j,v in enumerate(x["events"]):ep[i,j]=v
        for j,v in enumerate(x["quantities"]):np0[i,j]=v
        for j,v in enumerate(x["edges"]):edges[i,j]=v
        valid[i,:len(x["edges"])]=True
        if "gold" in x:
            gold[i]=k if x["gold"]<0 else x["gold"]
            known[i]=valid[i]&x["link_known"]
            for j,(actor,time) in x["links"].items():
                linked[i,j]=True
                if actor is not None or time is not None:
                    indexes.append((i,j))
                    actors.append(actor or (-1,-1))
                    times.append(time or (-1,-1))
    data=dict(story=story,query=query,event_spans=ep,quantity_spans=np0,edges=edges,valid=valid,
              gold=gold,link_known=known,linked=linked,aux_indexes=np.asarray(indexes,dtype=np.int64).reshape(-1,2),
              actors=np.asarray(actors,dtype=np.int64).reshape(-1,2),
              times=np.asarray(times,dtype=np.int64).reshape(-1,2))
    return {k:torch.from_numpy(v) for k,v in data.items()}


class EventEdgeLinker(nn.Module):
    """Shared byte encoder, query-conditioned physical edge and abstention score."""
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,DIM,padding_idx=0)
        self.layers=nn.ModuleList(nn.Conv1d(DIM,DIM,5,padding=2*d,dilation=d) for d in (1,2,4))
        self.norm=nn.LayerNorm(DIM)
        self.query_read=nn.Linear(DIM,DIM,bias=False)
        self.edge_head=nn.Sequential(nn.Linear(DIM*6+4,DIM*2),nn.Tanh(),nn.Linear(DIM*2,1))
        self.none_head=nn.Sequential(nn.Linear(DIM*2,DIM),nn.Tanh(),nn.Linear(DIM,1))
        self.aux_relation=nn.Sequential(nn.Linear(DIM*3,DIM),nn.Tanh(),nn.Linear(DIM,1))
        self.aux_evidence=nn.Linear(DIM*3,DIM*2)
        self.aux_token=nn.Linear(DIM,DIM,bias=False)

    def encode(self,text):
        valid=(text!=0).unsqueeze(1)
        h=self.emb(text).transpose(1,2)
        for layer in self.layers:
            h=(h+F.gelu(layer(h))*.5)*valid
        return self.norm(h.transpose(1,2))*valid.transpose(1,2)

    @staticmethod
    def span_pool(h,spans,weights):
        # Query-conditioned read of each physical span, amortized via prefix
        # sums over the story. No semantics are encoded in the span's ID.
        z=F.pad((h*weights.unsqueeze(-1)).cumsum(1),(0,0,1,0))
        w=F.pad(weights.cumsum(1),(1,0))
        first,last=spans.unbind(-1)
        ix=torch.arange(len(z),device=z.device)[:,None]
        return (z[ix,last]-z[ix,first])/(w[ix,last]-w[ix,first]).clamp_min(1e-5).unsqueeze(-1)

    @staticmethod
    def text_pool(h,text):
        return h.sum(1)/(text!=0).sum(1,keepdim=True).clamp_min(1)

    def forward(self,batch,*,detach_aux=False,include_aux=True):
        sh,qh=self.encode(batch["story"]),self.encode(batch["query"])
        query=self.text_pool(qh,batch["query"])
        weight=(torch.einsum("bld,bd->bl",sh,self.query_read(query))/(DIM**.5)).clamp(-4,4).exp()
        base_weight=torch.ones_like(weight)
        ev=self.span_pool(sh,batch["event_spans"],weight)
        qu=self.span_pool(sh,batch["quantity_spans"],weight)
        ev0=self.span_pool(sh,batch["event_spans"],base_weight) if include_aux else None
        qu0=self.span_pool(sh,batch["quantity_spans"],base_weight) if include_aux else None
        ix=torch.arange(len(sh),device=sh.device)[:,None]
        ei,qi=batch["edges"].unbind(-1)
        e,q=ev[ix,ei],qu[ix,qi]
        ep,qp=batch["event_spans"][ix,ei],batch["quantity_spans"][ix,qi]
        length=(batch["story"]!=0).sum(-1)[:,None].clamp_min(1)
        pos=torch.stack((ep[...,0]/length,qp[...,0]/length,
                         (qp[...,0]-ep[...,1])/length,(qp[...,1]-ep[...,0])/length),-1)
        query_exp=query[:,None].expand_as(q)
        main=torch.cat((e,q,query_exp,e*q,e*query_exp,q*query_exp,pos),-1)
        score=self.edge_head(main).squeeze(-1).masked_fill(~batch["valid"],-1e4)
        none=self.none_head(torch.cat((query,self.text_pool(sh,batch["story"])),dim=-1))
        score=torch.cat((score,none),dim=-1)
        if not include_aux:
            return score,None
        # Story-side link truth must not change when only the question changes.
        e0,q0=ev0[ix,ei],qu0[ix,qi]
        role=torch.cat((e0,q0,e0*q0),dim=-1)
        if detach_aux:
            role=role.detach()
            sh=sh.detach()
        relation=self.aux_relation(role).squeeze(-1)
        ai,aj=batch["aux_indexes"].unbind(-1)
        who_when=self.aux_evidence(role[ai,aj]).reshape(-1,2,DIM)
        text=self.aux_token(sh[ai])
        evidence=torch.einsum("nid,nld->nil",who_when,text)/(DIM**.5)
        evidence=evidence.masked_fill(batch["story"][ai,None,:]==0,-1e4)
        return score,(relation,evidence)


def _span_loss(z,span):
    use=span[:,0]>=0
    if not bool(use.any()):
        return z.sum()*0
    z,p=z[use],span[use]
    t=torch.arange(z.shape[1],device=z.device).view(1,-1)
    yes=(t>=p[:,0,None])&(t<p[:,1,None])
    return (z.logsumexp(-1)-z.masked_fill(~yes,-1e4).logsumexp(-1)).mean()


def objective(model,batch,arm):
    scores,(links,evidence)=model(batch,detach_aux=arm=="detached")
    task=F.cross_entropy(scores,batch["gold"])
    use=batch["link_known"]
    edge=F.binary_cross_entropy_with_logits(links[use],batch["linked"][use].to(links.dtype)) if bool(use.any()) else links.sum()*0
    actor=_span_loss(evidence[:,0],batch["actors"])
    when=_span_loss(evidence[:,1],batch["times"])
    aux=(edge+actor+when)/3.
    return task+AUX_WEIGHT*aux,(task,edge,actor,when),scores


def load_linker(weights):
    state,meta=public_model(Path(weights))
    if meta.get("schema")!=SCHEMA or meta.get("arm") not in ARMS:
        raise ValueError("unexpected event-edge checkpoint")
    model=EventEdgeLinker()
    model.load_state_dict(state,strict=True)
    return model.eval(),meta


@torch.inference_mode()
def score_row(model,row):
    """All physical edge scores and abstention, without labels or answer access."""
    z=encode_row(row)
    s,_=model(collate([z]),include_aux=False)
    scores=s[0,:len(z["edges"])].tolist()
    none=float(s[0,-1])
    edges=[dict(event_id=a,quantity_id=b,score=v) for (a,b),v in zip(z["edge_ids"],scores,strict=True)]
    winner=max(range(len(scores)+1),key=(scores+[none]).__getitem__)
    pred=None if winner==len(scores) else list(z["edge_ids"][winner])
    return dict(scores=edges,none_score=none,prediction=pred)


def _digest(data):
    return sha256(data).hexdigest()


def fit(a, *, model_class=EventEdgeLinker, batch_collate=collate, row_encoder=encode_row,
        variant=None, variant_source=None):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    raw=a.data.read_bytes()
    if len(raw)>8_000_000:
        raise ValueError("event-edge corpus exceeds cap")
    rows=json.loads(raw)
    if isinstance(rows,dict):rows=rows["rows"]
    if not isinstance(rows,list) or not 12<=len(rows)<=4000:
        raise ValueError("unexpected event-edge corpus size")
    rows=[row_encoder(r,supervised=True) for r in rows]
    coverage=dict(rows=len(rows),supported=sum(r["gold"]>=0 for r in rows),
                  link_rows=sum(r["link_known"] for r in rows),
                  links=sum(len(r["links"]) for r in rows),
                  actor_spans=sum(p is not None for r in rows for p,_ in r["links"].values()),
                  time_spans=sum(p is not None for r in rows for _,p in r["links"].values()))
    if not coverage["supported"] or not coverage["links"]:
        raise ValueError("missing task or link supervision")
    data_fields=("story","query","events","quantities","edges")
    encoded_sha=_digest(json.dumps([[r[k] for k in data_fields] for r in rows],separators=(",",":")).encode())
    def sampled(step):
        rng=np.random.default_rng(np.random.SeedSequence([109733,a.seed,step]))
        return rng.integers(0,len(rows),12)
    order_sha=sha256()
    for j in range(1,a.steps+1):
        order_sha.update(sampled(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=model_class()
    task_params=[p for k,p in model.named_parameters() if not k.startswith("aux_")]
    aux_params=[p for k,p in model.named_parameters() if k.startswith("aux_")]
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,lr=.003,
             weight_decay=.01,batch_size=12,aux_weight=AUX_WEIGHT,data_sha256=_digest(raw),
             code_sha256=_digest(Path(__file__).read_bytes()),coverage=coverage,
             encoded_input_sha256=encoded_sha,fit_order_sha256=order_sha.hexdigest(),
             parameters=sum(v.numel() for v in model.parameters()),
             initialization_sha256=_digest(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())))
    if variant is not None:
        cfg.update(variant=variant,variant_source_sha256=_digest(variant_source.read_bytes()),
                   alignment_feature_sha256=_digest(b"".join(r["word_features"].tobytes() for r in rows)))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed event-edge resume contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,history=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,history=0,[]
    prior_cpu=sum(x["segment_cpu"] for x in history)
    prior_wall=sum(x["segment_wall"] for x in history)
    window_cpu,window_wall=cpu,wall
    model.train()
    for step in range(old+1,a.steps+1):
        batch=batch_collate([rows[i] for i in sampled(step)])
        loss,parts,scores=objective(model,batch,a.arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(task_params,1.)
        nn.utils.clip_grad_norm_(aux_params,1.)
        opt.step()
        if step%75==0 or step==a.steps:
            now_cpu,now_wall=process_time(),perf_counter()
            history.append(dict(step=step,task_loss=float(parts[0].detach()),
                                edge_loss=float(parts[1].detach()),actor_loss=float(parts[2].detach()),
                                time_loss=float(parts[3].detach()),
                                exact=int((scores.argmax(-1)==batch["gold"]).sum()),count=len(scores),
                                segment_cpu=now_cpu-window_cpu,segment_wall=now_wall-window_wall))
            save(cp,dict(step=step,contract=cfg,history=history,model=model.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            window_cpu,window_wall=now_cpu,now_wall
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=cfg,results=coverage,steps=a.steps,starting_step=old,history=history,
                weights_sha256=_digest(w.read_bytes()),cpu_seconds=prior_cpu+process_time()-cpu,
                wall_seconds=prior_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    p=a.out/"result.tmp"
    p.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    p.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--steps",type=int,default=450)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 0<=a.seed<2**31 or not 1<=a.steps<=700:
        p.error("bounded CPU-only event-edge fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
