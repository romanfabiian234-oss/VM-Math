"""Second independent textual value probe, with explicit regular anchor aliases."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from audit_value_swap import accepted
from null_value_pointer import NullPointer,predictions
from portable_optimizer import public_model
from train_discrete_linear_system import source
from value_word_binder import SPECIAL,encode


def seal(raw):
    rows=json.loads(raw);ids=[f"Q{i:02}" for i in range(1,9)]+[f"Z{i:02}" for i in range(1,5)]
    if [q["id"] for q in rows]!=ids:raise ValueError("probe IDs")
    keys=[]
    for r in rows:
        a=r["answer"];v=r["values"]
        if a is not None:
            c,x,y,b=v;got=source(tuple(map(F,(1,1,c,x,y,b))),24,fused=True)
            if got[1]!=0 or got[5]!=tuple(a):raise ValueError(r["id"])
            m={k:i for i,k in enumerate(SPECIAL)}
            tokens,units,nums,ends=encode(r["text"],r["entities"],m,aliases=True)
            spans=[]
            for i,number in enumerate(v):
                seen=[j for j,z in nums.items() if z==number and units[j]==(1 if i==0 else 2)]
                correct=2 if i==0 and r["count_decoy"] else 1
                if len(seen)!=correct:raise ValueError(f"ambiguous key at {r['id']}")
                spans.append(ends[seen[-1]])
            keys.append(tuple(spans))
        else:keys.append(None)
    return rows,keys,dict(n=len(rows),fixture_sha256=sha256(raw).hexdigest(),span_seal=hash_doc(keys))


@torch.inference_mode()
def decode(m,v,q,owners,aliases):
    x,u,n,e=encode(q,owners,v,aliases=aliases)
    p,g,a=m(torch.tensor(x[None]));z=predictions(p[0],g[0],a[0],torch.tensor(u),n,True)
    return None if z is None else (z[0],tuple(e[j] for j in z[1]))


def measure(rows,keys,m,v,p):
    sums={};details=[]
    for q,k in zip(rows,keys):
        names=tuple(q["entities"]);text=q["text"]
        for mode,aliases,swap in (("exact_anchor",False,False),("lexical_alias",True,False),("alias_and_entity_swap",True,True)):
            z=None
            try:
                z=decode(m,v,text,names,aliases)
                if swap and z is not None:
                    w=decode(m,v,text,names[::-1],aliases)
                    if w is None or (w[1][0],w[1][2],w[1][1],w[1][3])!=z[1]:z=None
            except ValueError:lex=False
            else:lex=True
            total=sums.setdefault(mode,Counter(n=0,lexical=0,positive=0,answers_exact=0,spans_exact=0,
                                               count_decoys=0,count_decoy_span_exact=0,negative=0,false_accept=0))
            total["n"]+=1;total["lexical"]+=int(lex)
            sol,reason=accepted(z[0],p) if z is not None else (None,"decline")
            if q["answer"] is not None:
                total["positive"]+=1;total["answers_exact"]+=int(sol==q["answer"])
                total["spans_exact"]+=int(z is not None and z[1]==k)
                if q["count_decoy"]:
                    total["count_decoys"]+=1
                    total["count_decoy_span_exact"]+=int(z is not None and z[1][0]==k[0])
            else:
                total["negative"]+=1;total["false_accept"]+=int(sol is not None)
            details.append([q["id"],mode,lex,reason,bool(k is not None and z is not None and k==z[1])])
    return dict(summary=sums,details=details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--limited",type=Path);p.add_argument("--diverse",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows,keys,h=seal(a.input.read_bytes())
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if any(z is None for z in (a.seed,a.out,a.limited,a.diverse)):p.error("need --seed with both weights, --out")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        b=stack(a.seed,a.stack);ev={}
        for arm,w in (("limited",a.limited),("diverse",a.diverse)):
            state,meta=public_model(w)
            if (meta["seed"],meta["arm"])!=(a.seed,arm):raise ValueError("incorrect model")
            m=NullPointer(len(meta["vocab"])).eval();m.load_state_dict(state)
            ev[arm]=measure(rows,keys,m,meta["vocab"],b)
        t=dict(seal=h,seed=a.seed,results=ev,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(t,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(t))
