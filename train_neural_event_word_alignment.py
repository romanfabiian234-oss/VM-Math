"""Learn query-word evidence for physical event edges; compare shuffled correspondence."""
import argparse
from hashlib import sha256
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from portable_optimizer import public_model
from train_neural_event_edge_linker import (
    DIM, EventEdgeLinker, _text, collate, encode_row, fit,
)

WORD=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
STORY_TOKEN=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+",re.UNICODE)
WORD_CAP=64
MODES=("aligned","permuted")


def fold(x):
    return x.casefold().replace("’","'")


def normalized_word(x):
    x=fold(x)
    if x.endswith("'s"): x=x[:-2]
    return x


def aligned_encode(row,mode,*,supervised=False):
    # Never consume a caller-supplied subset; use exactly the public product.
    public={k:v for k,v in row.items() if k!="edges"}
    base=encode_row(public,supervised=supervised)
    story,query=row["story"],row["query"]
    _,q_offsets=_text(query,320)
    q_words=list(WORD.finditer(query))
    if len(q_words)>WORD_CAP:
        raise ValueError("too many query words to align")
    q_spans=[(q_offsets[m.start()],q_offsets[m.end()]) for m in q_words]
    qm=[normalized_word(z[0]) for z in q_words]
    sw=[(normalized_word(m[0]),m.start(),m.end()) for m in STORY_TOKEN.finditer(story)]
    ne=len(base["edges"]); nq=len(q_spans)
    marks=np.zeros((ne,nq,4),dtype=np.float32)
    geometry=np.zeros((ne,2),dtype=np.float32)
    span=lambda x:(x["start"],x["end"])
    for i,(e,q) in enumerate(base["edges"]):
        elo,ehi=span(row["events"][e]); clo,chi=span(row["quantities"][q])
        event={t for t,a,b in sw if elo<=a<b<=ehi}
        before={t for t,a,b in [z for z in sw if z[2]<=clo][-4:]}
        after={t for t,a,b in [z for z in sw if z[1]>=chi][:4]}
        # Distances come from the input geometry, not annotation labels.
        arg_owner=next((j for j,s in enumerate(row["events"]) if s["start"]<=clo<chi<=s["end"]),None)
        distance=0 if arg_owner is None else int(arg_owner)-e
        geometry[i]=[max(-2,min(2,distance))/2, float(elo<=clo<chi<=ehi)]
        for j,z in enumerate(qm):
            marks[i,j]=(z in event,z in before,z in after,z in event and (z in before or z in after))
    if mode=="permuted" and nq>1:
        # A fixed rotation could be inverted; vary rotation by the public inputs.
        salt=int.from_bytes(sha256((story+"\0"+query).encode()).digest()[:4],"little")
        marks=np.roll(marks,1+salt%(nq-1),axis=1)
    base.update(word_features=marks,word_spans=q_spans,word_geometry=geometry)
    return base


def aligned_collate(rows):
    b=collate(rows)
    batch,n=b["valid"].shape
    w=max(1,max(len(x["word_spans"]) for x in rows))
    features=np.zeros((batch,n,w,4),dtype=np.float32)
    geom=np.zeros((batch,n,2),dtype=np.float32)
    spans=np.zeros((batch,w,2),dtype=np.int64)
    count=np.zeros((batch,w),dtype=bool)
    for i,x in enumerate(rows):
        j=len(x["word_spans"]);k=len(x["edges"])
        if j:
            features[i,:k,:j]=x["word_features"]
            spans[i,:j]=x["word_spans"];count[i,:j]=True
        geom[i,:k]=x["word_geometry"]
    b.update(word_features=torch.from_numpy(features),word_geometry=torch.from_numpy(geom),
             word_spans=torch.from_numpy(spans),word_valid=torch.from_numpy(count))
    return b


class WordAligned(EventEdgeLinker):
    def __init__(self):
        super().__init__()
        self.word_head=nn.Sequential(nn.Linear(DIM,DIM),nn.GELU(),nn.Linear(DIM,4))
        self.geometry_head=nn.Linear(2,1,bias=False)

    def forward(self,batch,*,detach_aux=False,include_aux=True):
        scores,aux=super().forward(batch,detach_aux=detach_aux,include_aux=include_aux)
        h=self.encode(batch["query"])
        mask=batch["query"]!=0
        words=self.span_pool(h,batch["word_spans"],mask.to(h.dtype))
        hints=self.word_head(words)*batch["word_valid"].unsqueeze(-1)
        word_scores=torch.einsum("bekf,bkf->be",batch["word_features"],hints)
        denom=batch["word_valid"].sum(-1,keepdim=True).clamp_min(1).sqrt()
        rank=scores[:,:-1]+word_scores/denom+self.geometry_head(batch["word_geometry"]).squeeze(-1)
        return torch.cat((rank.masked_fill(~batch["valid"],-1e4),scores[:,-1:]),dim=-1),aux


def load_linker(weights):
    tensors,meta=public_model(weights)
    if meta.get("variant")!="word-align-v1" or meta.get("arm") not in MODES:
        raise ValueError("wrong alignment checkpoint")
    model=WordAligned()
    model.load_state_dict(tensors,strict=True)
    return model.eval(),meta


@torch.inference_mode()
def score_row(model,row,mode):
    z=aligned_encode(row,mode)
    score,_=model(aligned_collate([z]),include_aux=False)
    sz=len(z["edges"]);v=score[0,:sz].tolist();none=score[0,-1].item()
    winner=max(range(sz+1),key=([*v,none]).__getitem__)
    return dict(scores=[dict(event_id=a,quantity_id=b,score=s) for (a,b),s in zip(z["edge_ids"],v,strict=True)],
                prediction=None if winner==sz else list(z["edge_ids"][winner]),none_score=none)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",required=True,choices=MODES)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--threads",type=int,default=1,choices=(1,))
    p.add_argument("--steps",type=int,default=450,choices=(450,))
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    print(fit(a,model_class=WordAligned,batch_collate=aligned_collate,
              row_encoder=lambda r,**options:aligned_encode(r,a.arm,**options),
              variant="word-align-v1",variant_source=Path(__file__)))
