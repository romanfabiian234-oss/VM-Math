"""A fresh held DEV panel for token-side representation on ordered roles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_tabmwp_operand_scope_v183 import cohort
from tabmwp_reversal_v190 import choose,pack
from experiment_queue import atomic

FRAMES=(
 ("Let {a} be the starting value, and let {b} be the value taken away. State the signed result.",
  "Let {a} be the value taken away, and let {b} be the starting value. State the signed result."),
 ("In the subtraction use {a} as the value before reduction, and use {b} as the reduction.",
  "In the subtraction use {a} as the reduction, and use {b} as the value before reduction."),
)
MIN=55
def block(root):
    raw, receipt=cohort(root)
    held=[];natural=[]
    for row in raw['dev']:
        if row['op']!='-':continue
        ab=choose(row)
        if ab is None:continue
        a,b=ab;i,j=row['ij']
        key=sha256(json.dumps(row['table'],sort_keys=True).encode()).hexdigest()
        if int(key[:8],16)%2:a,b=b,a;i,j=j,i
        natural.append(row)
        for f,frames in enumerate(FRAMES):
            for k,fr in enumerate(frames):
                left,right=(i,j) if k==0 else (j,i)
                held.append(dict(row,question=fr.format(a=a,b=b),ij=(left,right),
                                 answer=row['cells'][left][2]-row['cells'][right][2],gid=key,family=f,variant=k))
    seal=sha256(json.dumps(held,sort_keys=True).encode()).hexdigest()
    return held,natural,dict(groups=len(natural),rows=len(held),seal=seal,admitted=len(natural)>=MIN,
                            parent_dev_seal=receipt['result']['dev']['seal'],minimum=MIN,
                            scope='Source-internal official DEV, novel authored templates, tables and masked native questions disjoint from TRAIN. No official TEST results.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,block(a.source)[2])
