"""Calibrate abstention using development only; challenge relative scores on new renderers."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import log
from pathlib import Path
from random import Random
import re
from time import process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from portable_optimizer import public_model
from train_value_support_verifier import atom,document_hash,evaluate,seal_groups,threshold
from value_scope_verifier import ScopeSupport,scoped_features
from value_support_data import Rect
from value_support_verifier import to_candidates


GENRES=("kiosk", "studio", "foyer", "depot", "pavilion", "terrace")
SYMBOLS=("wooden pins","paper stencils","fiber pads","glass rings","tin caps","rope wraps",
         "wool bands","wax blocks","steel tokens")
VIEWS=("absolute","runner_up_margin","normalized_mass","counterfactual_signal")


def new_records():
    rows=[]
    for i in range(64):
        g=Random(726659311+i*86689)
        names=tuple(g.sample(SYMBOLS,2));a,b=names
        c,P,Q=g.randrange(46,71),g.randrange(9,30),g.randrange(31,59)
        x=g.randrange(5,30);y=c-x;r=P*x+Q*y
        events=g.sample(GENRES,2)
        def block(j,missing):
            site=events[j]
            variants=(
                f"Filed on behalf of the {site}: at @B apiece there were {b}; at @A apiece there were {a}. "
                f"Its tally lists @D articles and its net purchase is @R.",
                f"From the {site} records, @R arrived against @D completed orders. "
                f"@A buys each of the {a}, whereas @B buys each of the {b}.",
                f"For the {site}, labeled @A and @B in that order are {a} and {b}. "
                f"Customers bought @D in aggregate, paying @R.",
            )
            s=variants[(i+j)%len(variants)]
            vals=dict(D=str(c),A=f"{P} cents",B=f"{Q} cents",R=f"{r} cents")
            parts=[];key={};k=0
            for m in re.finditer(r"@[DABR]",s):
                parts.append(s[k:m.start()]);t=m[0][1]
                q="no receipt amount" if t=="R" and missing else vals[t]
                start=sum(map(len,parts));parts.append(q)
                if q==vals[t]:key[t]=(start,start+len(q))
                k=m.end()
            return "".join(parts)+s[k:],key
        def make(goal,missing):
            query=f"How many {a} and {b} were purchased for the {events[goal]}?"
            # Transfer includes a leading question and reordered source blocks.
            parts=[query+" "] if i%2 else []
            off=[]
            for j in range(2):
                s,p=block(j,missing and j==goal);h=sum(map(len,parts));parts.append(s+" ")
                off.append({k:(h+l,h+r) for k,(l,r) in p.items()})
            if not i%2:parts.append(query)
            key=[tuple(off[q][role] for q,role in zip(sel,"DABR"))
                 for sel in product((0,1),repeat=4) if all(k in off[j] for j,k in zip(sel,"DABR"))]
            randomizer=Random(9009117+i*7);randomizer.shuffle(key)
            gold=None if missing else tuple(off[goal][k] for k in "DABR")
            return Rect("".join(parts).strip(),names,tuple(key),gold,(c,P,Q,r) if gold else None,
                        (x,y) if gold else None,"fresh_genre",f"L{i:03}")
        rows.extend((make(0,False),make(1,False),make(i%2,True)))
    return rows


@torch.inference_mode()
def views(model,v,r):
    x,q,_,n,ends=scoped_features(r.text,r.names,v,"aligned")
    y,_,_,_,_=scoped_features(r.text,r.names,v,"erased")
    cand=to_candidates(r.rows,ends)
    if not len(cand):return {k:(None,None,None) for k in VIEWS}
    args=(torch.as_tensor(q[None]),torch.as_tensor(cand[None]))
    p=model(torch.as_tensor(x[None]),*args)[0]
    b=model(torch.as_tensor(y[None]),*args)[0]
    ix=int(p.argmax());raw=float(p[ix]);runner=float(torch.topk(p,2).values[1]) if len(p)>1 else raw
    values=tuple(n[j] for j in cand[ix]);spans=r.rows[ix]
    # All policies rank identically, only refusal changes. Normalize the
    # mass for candidate count so a single candidate does not imply certainty.
    scores=(raw,raw-runner, float(F.log_softmax(p,0)[ix])+log(len(p)) if len(p)>1 else 0.,
        raw-float(b[ix]))
    return {k:(s,spans,values) for k,s in zip(VIEWS,scores)}


def run(a,r,v,d,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    w=a.weights;st,k=public_model(w);m=ScopeSupport(len(v)).eval();m.load_state_dict(st)
    if (k["seed"],k["mode"],k["vocab"])!=(a.seed,"aligned",v):raise ValueError("wrong model")
    core=stack(a.seed,a.stack);m_dev=[views(m,v,r) for r in d["dev"]]
    limits={m:threshold(list(zip(d["dev"],[x[m] for x in m_dev]))) for m in VIEWS}
    rs={}
    for family,rows in (("dev",d["dev"]),("known_structure_diagnostic",d["structure"]),("fresh_genre",r)):
        q=[views(m,v,r) for r in rows];out={}
        for mode in VIEWS:
            mv=[b[mode] for b in q]
            out[mode]=evaluate(rows,mv,limits[mode],core)
            # After precomputed acceptance only: actual threshold coverage
            # and rank are reported independently of the output arithmetic.
        rs[family]=out
    res=dict(seed=a.seed,seal=seal,limits=limits,version=1,results=rs,
             weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c)
    atom(a.out,res)
    print(json.dumps({f:{m:s["counts"] for m,s in h.items()} for f,h in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--out",type=Path);p.add_argument("--weights",type=Path);p.add_argument("--seal",action="store_true")
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));a=p.parse_args()
    v,d,h=seal_groups();new=new_records()
    for r in new:
        x,q,u,n,s=scoped_features(r.text,r.names,v,"aligned")
        k=to_candidates(r.rows,s)
        if r.gold is not None and r.gold not in r.rows:raise ValueError("missing positive candidate")
        if r.values and any(tuple(n[j] for j in i)!=r.values for i in k):raise ValueError("not matched")
    seal=dict(n=len(new),fresh_genre=document_hash([x.__dict__ for x in new]),dev=h["dev"],known=h["structure"])
    if a.seal:print(json.dumps(seal))
    elif any(q is None for q in (a.seed,a.out,a.weights)):p.error("need seed, weights and output")
    else:run(a,new,v,d,seal)
