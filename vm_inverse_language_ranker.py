"""CPU-sized matched neural rankers: text/mention grounding to typed relations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model


TOKEN = re.compile(r"[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|[^\w\s]", re.UNICODE)
ARMS = ("aligned", "shuffled")
DIM = 24
SCHEMA = "vm_inverse_language_v1"


def _tokens(text):
    if not isinstance(text,str):
        raise ValueError("expected text")
    seq=list(TOKEN.finditer(text))
    if not 1<=len(seq)<=160:
        raise ValueError("unsupported token count")
    return seq


def _span(span, seq, text):
    if (not isinstance(span,(list,tuple)) or len(span)!=2
            or any(type(i) is not int for i in span) or not 0<=span[0]<span[1]<=len(text)):
        raise ValueError("invalid source span")
    ids=[j for j,m in enumerate(seq) if span[0]<m.end() and m.start()<span[1]]
    if not ids:
        raise ValueError("empty source span")
    return ids[0],ids[-1]+1


def build_vocab(rows):
    words=sorted({m.group().lower() for r in rows for m in _tokens(r["text"])})
    if len(words)>12000:
        raise ValueError("bounded vocabulary")
    return ("<pad>","<unk>",*words)


def encode_row(row,vocab):
    """Encode raw text, target character span and typed candidate spans."""
    text=row["text"]
    seq=_tokens(text)
    dic=vocab if isinstance(vocab,dict) else dict(zip(vocab,range(len(vocab))))
    token=[dic.get(m.group().lower(),1) for m in seq]
    target=_span(row["target_span"],seq,text)
    candidates=[]
    for k,c in enumerate(row["candidates"]):
        if c.get("kind")=="abstain":
            if set(c)!={"kind"} or k+1!=len(row["candidates"]):
                raise ValueError("abstention must be the sole final sentinel")
            candidates.append(([target],[8]))
            continue
        if "kind" in c:
            raise ValueError("unexpected candidate kind")
        spans=[_span(q,seq,text) for q in c["spans"]]
        edges=c["edges"]
        if (not 1<=len(spans)==len(edges)<=12 or any(
                len(z)!=2 or type(z[0]) is not int or type(z[1]) is not int
                or not 0<=z[0]<4 or not 0<=z[1]<2 for z in edges)):
            raise ValueError("each relation edge needs an oriented operation and operand span")
        candidates.append((spans,[2*q[0]+q[1] for q in edges]))
    gold=row.get("gold")
    if not 2<=len(candidates)<=24 or (gold is not None and (
            type(gold) is not int or not 0<=gold<len(candidates))):
        raise ValueError("invalid candidate list or gold index")
    return token,target,candidates,gold


def _context_control(token,target,candidates,rng):
    # Leave every candidate operand mention and the requested target untouched.
    # Break the alignment of remaining contextual words at equal token budget.
    fixed=set(range(*target))
    for spans,_ in candidates:
        for span in spans:
            fixed.update(range(*span))
    active=[i for i in range(len(token)) if i not in fixed]
    result=token.copy()
    for i,j in zip(active,rng.permutation(active)):
        result[i]=token[j]
    return result


def collate(rows,arm="aligned",rng=None):
    lens=[len(r[0]) for r in rows]; b=len(rows); w=max(lens)
    k=max(len(r[2]) for r in rows)
    h=max(len(s) for r in rows for s,_ in r[2])
    tok=np.zeros((b,w),np.int64)
    target=np.zeros((b,w),bool)
    span=np.zeros((b,k,h,w),bool)
    op=np.zeros((b,k,h),np.int64)
    edge=np.zeros((b,k,h),bool)
    valid=np.zeros((b,k),bool)
    gold=np.full(b,-1,np.int64)
    for j,(t,q,cs,g) in enumerate(rows):
        tok[j,:len(t)]=_context_control(t,q,cs,rng) if arm=="shuffled" else t
        target[j,slice(*q)]=True
        if g is not None:gold[j]=g
        for v,(ss,oo) in enumerate(cs):
            valid[j,v]=True
            op[j,v,:len(oo)]=oo
            edge[j,v,:len(oo)]=True
            for h0,s0 in enumerate(ss):
                span[j,v,h0,slice(*s0)]=True
    return tuple(torch.from_numpy(z) for z in (tok,np.asarray(lens),target,span,op,edge,valid,gold))


class LanguageRanker(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.emb=nn.Embedding(vocab_size,DIM,padding_idx=0)
        self.encoder=nn.GRU(DIM,DIM,bidirectional=True,batch_first=True)
        self.operator=nn.Embedding(9,8)
        self.relation=nn.GRUCell(DIM*4+8,DIM)
        self.head=nn.Linear(DIM,1)

    def forward(self,tok,length,target,span,op,edge,valid):
        x=self.emb(tok)
        packed=nn.utils.rnn.pack_padded_sequence(x,length.cpu(),batch_first=True,enforce_sorted=False)
        st,_=self.encoder(packed)
        st,_=nn.utils.rnn.pad_packed_sequence(st,batch_first=True,total_length=tok.shape[1])
        who=torch.einsum("bl,bld->bd",target.to(st.dtype),st)/target.sum(-1,keepdim=True).clamp_min(1)
        words=torch.einsum("bkhl,bld->bkhd",span.to(st.dtype),st)/span.sum(-1,keepdim=True).clamp_min(1)
        b,k,h=op.shape
        who=who[:,None,:].expand(b,k,-1).reshape(b*k,-1)
        state=st.new_zeros((b*k,DIM))
        for j in range(h):
            cur=torch.cat((who,words[:,:,j].reshape(b*k,-1),self.operator(op[:,:,j]).reshape(b*k,-1)),-1)
            state=torch.where(edge[:,:,j].reshape(-1,1),self.relation(cur,state),state)
        return self.head(state).reshape(b,k).masked_fill(~valid,-1e4)


def load_ranker(path):
    path=Path(path)
    weights,cfg=public_model(path)
    if cfg.get("schema")!=SCHEMA:raise ValueError("different language ranker schema")
    with np.load(path,allow_pickle=False) as z:
        vocab=tuple(str(s) for s in z["vocab"])
    if sha256(json.dumps(vocab,separators=(",",":")).encode()).hexdigest()!=cfg["vocab_sha256"]:
        raise ValueError("vocabulary hash mismatch")
    model=LanguageRanker(len(vocab))
    model.load_state_dict(weights)
    return model.eval(),vocab,cfg


@torch.inference_mode()
def rank_row(model,vocab,row):
    """Return one score per provided candidate in original order; higher wins."""
    x=collate([encode_row(row,vocab)])
    return model(*x[:-1])[0].tolist()


def _hash(p):
    return sha256(p.read_bytes()).hexdigest()


def _write_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    data=json.loads(a.data.read_text())
    if isinstance(data,dict):data=data["rows"]
    if not 2<=len(data)<=4000:raise ValueError("bounded training corpus")
    vocab=build_vocab(data)
    dic={w:j for j,w in enumerate(vocab)}
    rows=[encode_row(r,dic) for r in data]
    if any(z[-1] is None for z in rows):raise ValueError("gold absent in training data")
    torch.manual_seed(a.seed)
    model=LanguageRanker(len(vocab))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,lr=.004,
             batch_size=16,weight_decay=.01,data_sha256=_hash(a.data),code_sha256=_hash(Path(__file__)),
             vocab_sha256=sha256(json.dumps(vocab,separators=(",",":")).encode()).hexdigest(),
             initialization_sha256=sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest(),
             rows=len(rows),parameters=sum(t.numel() for t in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:raise ValueError("resume contract mismatch")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["optimizer"])
        old,hist=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,hist=0,[]
    for j in range(old+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([207918,a.seed,j]))
        x=collate([rows[k] for k in rng.integers(0,len(rows),cfg["batch_size"])],a.arm,rng)
        z=model(*x[:-1])
        loss=F.cross_entropy(z,x[-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            hist.append(dict(step=j,loss=float(loss.detach()),correct=int((z.argmax(-1)==x[-1]).sum()),count=len(z)))
            save(cp,dict(step=j,contract=cfg,model=model.state_dict(),optimizer=opt.state_dict(),history=hist))
            print(json.dumps(hist[-1]),flush=True)
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(vocab),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    result=dict(config=cfg,steps=a.steps,starting_step=old,history=hist,results={"training":hist[-1]},weights_sha256=_hash(p),
                cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    _write_json(a.out/"result.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    p=cli.add_subparsers(dest="mode",required=True).add_parser("fit")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=cli.parse_args()
    if not 0<=a.seed<2**31 or not 1<=a.steps<=650:cli.error("bounded local CPU experiment")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
