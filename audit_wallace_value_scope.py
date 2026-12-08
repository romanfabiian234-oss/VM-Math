"""Audit authentic value-problem scope without treating human normalization as raw reading."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
from time import process_time

import torch

from audit_adaptive_system_width import stack
from fused_learned_system import fused_minors
from learned_statement_bind import ConstraintBinder,emit,tokenize
from portable_optimizer import public_model
from train_discrete_linear_system import normalized,source
from train_signed_register_route import arrays

IDS=(3,9,10,11,12,17,22,23)


def freeze(rows,raw):
    if tuple(r["id"] for r in rows)!=IDS:raise ValueError("scope frozen to exact author items")
    for r in rows:
        count,a,b,total=r["values"];x,y=r["answer"]
        assert x+y==count and a*x+b*y==total and a!=b
        q=source(tuple(map(Fraction,(1,1,count,a,b,total))),24,fused=True)
        assert q[1]==0 and q[5]==(x,y)
    return dict(n=len(rows),intact_source_scope_ids=IDS,fixture_sha256=sha256(raw).hexdigest())


def run(rows,seed,base):
    tally=Counter(n=len(rows));details=[]
    path=base/f"neural-statement-compose-v1-permuted-{seed}-step1000.npz"
    w,g=public_model(path);v=g["vocabulary"];m=ConstraintBinder(len(v)).eval();m.load_state_dict(w)
    math=stack(seed,base)
    @torch.inference_mode()
    def model(q,names):
        x,n,p=tokenize(q,names,v);z,s=m(torch.tensor(x[None]),"relative")
        return emit(int(z.argmax(1)[0]),s.argmax(2)[0].tolist(),p,n)
    for row in rows:
        nm=tuple(row["names"]);count,a,b,c=row["values"];x,y=row["answer"]
        q=(1,1,count,a,b,c)
        bits=tuple((0,v,1) for v in q)
        s,n,d,_=arrays(24,[(bits,())])
        typed=normalized(fused_minors(s[0],n[0],d[0],*math))
        tally["typed_source_facts_exact"]+=int(typed[1]==0 and typed[5]==(x,y))
        try:
            tokenize(row["raw"],nm,v)
        except ValueError as e:raw_status=str(e)
        else:raw_status="lexically_readable"
        tally["raw_lexically_eligible"]+=int(raw_status=="lexically_readable")
        fac=gcd(a,b,c);aa,bb,cc=(k//fac for k in (a,b,c))
        exact_price=(aa,bb,cc);got=None
        if row["weighted_excerpt"] is not None:
            tally["author_excerpt_coverage"]+=1
            got=model(row["weighted_excerpt"],nm)
            tally["author_excerpt_exact_row"]+=int(got==exact_price)
        # System test after material reformatting, not part of the source prose benchmark.
        aliases=("adults","children") if not all(x.isalpha() for x in nm) else nm
        e,f=aliases
        rec0=model(f"count {e} and {f} together ; the total is {count}.",aliases)
        rec1=model(f"{e} cost {aa} each ; {f} cost {bb} each ; the bill is {cc}.",aliases)
        tally["human_reformatted_both_rows_exact"]+=int(rec0==(1,1,count) and rec1==exact_price)
        details.append(dict(id=row["id"],raw_interface=raw_status,author_excerpt_attempted=row["weighted_excerpt"] is not None,
                            author_excerpt_correct=(got==exact_price) if row["weighted_excerpt"] is not None else None))
    return dict(counts=tally,details=details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--seal",action="store_true");p.add_argument("--out",type=Path);a=p.parse_args()
    raw=a.input.read_bytes();rows=json.loads(raw);h=freeze(rows,raw)
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.out is None or a.seed is None:p.error("need --seed and --out")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        r=dict(seal=h,seed=a.seed,**run(rows,a.seed,a.stack),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
