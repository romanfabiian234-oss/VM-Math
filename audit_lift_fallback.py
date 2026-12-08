"""Independent positive controls where rational fallback rescues width expansion."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import torch

from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from audit_lifted_rational_system import expect
from lifted_rational_system import solve_lifted
from train_discrete_linear_system import normalized,UNIQUE


def cases():
    r=Random(7026117);rows=[]
    for i in range(24):
        a,b=r.sample((3301,3307,3313,3319,3323,3329,3331,3343,3347,3359,3361,3371),2)
        k=r.choice((-3,-1,1,2,4));row=(F(1,a),F(1,b),F(k,a),F(1,a),F(-1,b),F(k,a))
        if i%2:row=row[3:]+row[:3]
        if i%3==0:row=(row[1],row[0],row[2],row[4],row[3],row[5])
        m=expect(row)
        if m[0][1]!=UNIQUE or m[1]!="lift_overflow_original" or m[2][1]!=UNIQUE:raise ValueError("fallback coverage")
        rows.append((row,m))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=cases();h=dict(n=len(rows),seal=hash_doc(rows))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        c=process_time();b=stack(a.seed,a.stack);k=Counter()
        for q,(ref,branch,_,_,_) in rows:
            got=solve_lifted(*packed(q),*b)
            k["n"]+=1;k["exact"]+=int(normalized(got["result"])==ref and got["branch"]==branch)
        d=dict(seal=h,seed=a.seed,results=k,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(d))
