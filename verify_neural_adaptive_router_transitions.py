"""Exhaustive proof of projected adaptive comparator cells, plus a width audit."""

import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from train_neural_adaptive_control import (
    KINDS, RELATIONS, _bit_operand, _criterion, _kind, _train_operand, _words, load_router,
)


WIDTHS=(6,12,16,24,28)
SCHEMA="vm-adaptive-router-projected-transition-v1"


def _frozen(a):
    a=np.asarray(a,dtype=np.uint8)
    return np.frombuffer(a.tobytes(),dtype=np.uint8).reshape(a.shape)


def _relation(a,b):
    return 0 if a<b else 1 if a==b else 2


def _check_rows(inputs,expected,raw):
    rows=[]
    vals=[]
    for x,want,v in zip(inputs,expected,raw,strict=True):
        finite=bool(torch.isfinite(v).all())
        logits=[float(w) if bool(torch.isfinite(w)) else None for w in v]
        if finite:
            k=int(v.argmax())
            top,_=v.topk(2)
            margin=float(top[0])-float(top[1])
        else:
            k=None
            margin=None
        vals.append(1 if k is None else k)
        rows.append(dict(input=list(x),expected=RELATIONS[want],
                         predicted=None if k is None else RELATIONS[k],
                         logits=logits,margin=margin,finite=finite,
                         exact=bool(finite and k==want and margin>0)))
    return rows,vals


@torch.inference_mode()
def attest_projected_router(model):
    """Independently attest one-hot projected cells, not continuous recurrence."""
    w=model.scan[0].weight
    dev,dtype=w.device,w.dtype
    column=list(product(range(3),range(2),range(2)))
    prior,a,b=(torch.tensor(v,device=dev,dtype=torch.long) for v in zip(*column,strict=True))
    bit_pair=F.one_hot(2*a+b,num_classes=4)
    scan=model.scan(torch.cat((F.one_hot(prior,num_classes=3),bit_pair),dim=-1).to(dtype))
    want_scan=[s if s!=1 else _relation(l,r) for s,l,r in column]
    scan_rows,st=_check_rows(column,want_scan,scan)

    terminal=list(product(range(3),range(2),range(2)))
    rel,a,b=(torch.tensor(v,device=dev,dtype=torch.long) for v in zip(*terminal,strict=True))
    signed=model.signed(torch.cat((F.one_hot(rel,num_classes=3),a[:,None],b[:,None]),dim=-1).to(dtype))
    # Mixed signs of actual operands have established ordering; negative zero
    # is eliminated by the bit loader before this state is ever reached.
    want_signed=[(0 if l else 2) if l!=r else (2-s if l else s) for s,l,r in terminal]
    signed_rows,sg=_check_rows(terminal,want_signed,signed)
    complete=all(z["exact"] for z in (*scan_rows,*signed_rows))
    certified=bool(complete and model.arm=="full")
    cells=(np.asarray(st,dtype=np.uint8).reshape(3,4),np.asarray(sg,dtype=np.uint8).reshape(3,2,2))
    tables=tuple(_frozen(z) for z in cells) if certified else cells
    result=dict(certified=certified,arm=model.arm,
                scan=scan_rows,signed=signed_rows,total=24,exact=sum(
                    z["exact"] for z in (*scan_rows,*signed_rows)))
    return result,tables


def load_projected_router(weights):
    """Return verified immutable tables; incomplete projection is not exported."""
    model,_=load_router(weights)
    proof,tables=attest_projected_router(model)
    if not proof["certified"]:
        raise ValueError(f"adaptive router projection did not certify ({proof['exact']}/24, {proof['arm']})")
    return tables


def _raw_relation(tables,left,right):
    scan,sign=tables
    a,la=left;b,rb=right
    n=max(len(la),len(rb))
    pad_l,pad_r=n-len(la),n-len(rb)
    s=1
    for j in range(n):
        x=0 if j<pad_l else la[j-pad_l]
        y=0 if j<pad_r else rb[j-pad_r]
        s=scan[s,2*x+y]
    return int(sign[s,a,b])


def predict_projected(model,left,right,kind):
    """Predict from attested packed transition tables with no host decode."""
    if (not isinstance(model,(list,tuple)) or len(model)!=2
            or any(not isinstance(a,np.ndarray) or a.shape!=shape or a.dtype!=np.uint8 or a.flags.writeable
                   for a,shape in zip(model,((3,4),(3,2,2)),strict=True))):
        raise ValueError("expected frozen projected branch tables")
    kind=_kind(kind)
    r=_raw_relation(model,_bit_operand(left),_bit_operand(right))
    return bool(_criterion(r,kind))


def _panel(width,seed):
    top=(1<<width)-1
    rng=np.random.default_rng(np.random.SeedSequence([40015729,seed,width]))
    rows=[]
    for i in range(24):
        v=int(rng.integers(1,top))
        below=int(rng.integers(0,top))
        # Positive and negative equalities and zero are separate from near ties.
        rows.extend([("equal",v,v),("equal",-v,-v),("cross_sign",-v,v),("cross_sign",v,-v),
                     ("near",below,below+1),("near",-below,-(below+1))])
        for family,j in (("early_bit",width-1-i%min(3,width)),("late_bit",i%min(3,width))):
            mate=v^(1<<j)
            rows.extend(((family,v,mate),(family,-v,-mate)) if i%2 else
                        ((family,mate,v),(family,-mate,-v)))
        a,b=(int(x) for x in rng.integers(-top,top+1,size=2))
        rows.append(("wide_random",a,b))
    rows.extend([("edge",0,0),("edge",-top,top),("edge",top,-top),("edge",0,1),
                 ("edge",-1,0),("edge",0,-1),("edge",top,top-1),("edge",-top,-top+1)])
    return rows


@torch.inference_mode()
def _audit_width(model,tables,width,seed):
    panel=_panel(width,seed)
    packed=[(_train_operand(x,width),_train_operand(y,width)) for _,x,y in panel]
    encoded=_words(packed)
    dev=model.scan[0].weight.device
    soft=model(*(x.to(dev) for x in encoded)).argmax(-1).tolist()
    # A failing projection is evaluated only as a diagnostic; not exported.
    # For a swapped control, preserve its same input permutation here too.
    hard=[_raw_relation(tables,b,a) if model.arm=="swapped" and flip else _raw_relation(tables,a,b)
          for (a,b),flip in zip(packed,encoded[-1].tolist(),strict=True)]
    out=defaultdict(Counter)
    misses=[]
    for i,((family,a,b),p,q) in enumerate(zip(panel,soft,hard,strict=True)):
        want=_relation(a,b)
        branch={kind:(_criterion(p,kind)==_criterion(want,kind),_criterion(q,kind)==_criterion(want,kind))
                for kind in KINDS}
        for agg in (out["total"],out[family]):
            agg.update(n=1,soft_relation_exact=p==want,hard_relation_exact=q==want,agreed=p==q)
            for kind,(fine,discrete) in branch.items():
                agg.update({f"soft_{kind}_exact":fine,f"hard_{kind}_exact":discrete})
        if (p!=want or q!=want) and len(misses)<24:
            misses.append(dict(row=i,family=family,left=a,right=b,expected=RELATIONS[want],
                               soft=RELATIONS[p],hard=RELATIONS[q]))
    digest=sha256(json.dumps(panel,separators=(",",":")).encode()).hexdigest()
    return dict(width=width,fixture_sha256=digest,results=out,examples=misses)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    m,cfg=load_router(a.weights)
    if cfg.get("seed")!=a.seed:
        raise ValueError("weights do not match the requested seed")
    transition,tables=attest_projected_router(m)
    widths=(7,14,18,23,27) if a.novel_widths else WIDTHS
    panel_seed=a.seed+(6517 if a.novel_widths else 0)
    measured=[_audit_width(m,tables,k,panel_seed) for k in widths]
    results=dict(transition=transition,width_audits=measured,
                 projection_certified=transition["certified"],
                 soft_relation_exact=sum(x["results"]["total"]["soft_relation_exact"] for x in measured),
                 hard_relation_exact=sum(x["results"]["total"]["hard_relation_exact"] for x in measured),
                 comparisons=sum(x["results"]["total"]["n"] for x in measured))
    out=dict(config=dict(schema=SCHEMA,seed=a.seed,threads=a.threads,arm=cfg["arm"],widths=list(widths),panel_seed=panel_seed,
                         weights_sha256=sha256(a.weights.read_bytes()).hexdigest()),
             results=results,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w)
    p=a.out if a.out.suffix==".json" else a.out/"result.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)
    print(json.dumps({k:v for k,v in results.items() if k not in ("transition","width_audits")},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--novel-widths",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
