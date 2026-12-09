"""Explicit signed reversal, grouped by real TabMWP TRAIN tables."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from experiment_queue import atomic
from tabmwp_subtraction_v184 import load

# Each family has two questions. A and B occur in that exact order in both,
# but the desired signed direction reverses. No "more/less" truth assumption.
FIT=(
 ("Start with the entry for {a}, then subtract the entry for {b}. What is the signed result?",
  "Subtract the entry for {a} from the entry for {b}. What is the signed result?"),
 ("Use {a} as the minuend and {b} as the subtrahend. Find the signed difference.",
  "Use {a} as the subtrahend and {b} as the minuend. Find the signed difference."),
 ("The value of {a} comes first and {b} is taken away. What number is left?",
  "The value of {a} is taken away and {b} comes first. What number is left?"),
)
HELD=(
 ("For {a} take its value and reduce it by the entry under {b}; report the signed number.",
  "For {a} use its value as the reduction from the entry under {b}; report the signed number."),
 ("Treat the value labeled {a} as your starting number; use {b} as the amount removed.",
  "Treat the value labeled {a} as the amount removed; use {b} as your starting number."),
)
GATE=(160,45)
def entity(c, dim):
    return c[dim].strip()
def choose(r):
    x,y=(r['cells'][i] for i in r['ij'])
    # Direction is anchored to a row label vs a column label, never supplied as a slot ID.
    if x[0]==y[0] and x[1]!=y[1]:d=4
    elif x[1]==y[1] and x[0]!=y[0]:d=3
    else:return None
    a,b=(entity(c,d) for c in (x,y))
    if not (a and b) or a==b or a in b or b in a:return None
    if not all(re.fullmatch(r'[a-z0-9][a-z0-9 &/().,%-]{0,26}', s) for s in (a,b)):return None
    # Need the nominated labels to distinguish candidate cells without gold row/column ID inputs.
    if any(sum(entity(c,d)==s for c in r['cells'])!=1 for s in (a,b)):return None
    if x[2]==y[2]:return None
    return a,b
def pack(root):
    rows,parent=load(root,False)
    sources={'fit':[],'held':[]};out={'fit':[],'held':[]}
    for row in rows:
        x=choose(row)
        if not x:continue
        key=sha256(json.dumps(row['table'],sort_keys=True).encode()).hexdigest()
        split='held' if int(key[:8],16)%5==0 else 'fit'
        a,b=x; raw_a,raw_b=row['ij']
        # Equalize the relation between mention order and the natural question's gold direction.
        if int(key[8:16],16)%2:
            a,b=b,a;raw_a,raw_b=raw_b,raw_a
        sources[split].append(row)
        for fam,frames in enumerate(FIT if split=='fit' else HELD):
            for z,frame in enumerate(frames):
                q=frame.format(a=a,b=b)
                ij=(raw_a,raw_b) if z==0 else (raw_b,raw_a)
                val=row['cells'][ij[0]][2]-row['cells'][ij[1]][2]
                out[split].append(dict(row,question=q,ij=ij,answer=val,gid=key,family=fam,variant=z))
    res={split:dict(groups=len(sources[split]),rows=len(out[split]),
         seal=sha256(json.dumps(out[split],sort_keys=True).encode()).hexdigest(),
         natural_seal=sha256(json.dumps(sources[split],sort_keys=True).encode()).hexdigest(),
         positive_first=sum(r['answer']>0 for r in out[split] if r['variant']==0)) for split in sources}
    keys={s:{r['gid'] for r in out[s]} for s in out}
    assert not keys['fit']&keys['held']
    assert all(sum(r['answer']>0 for r in rows0)==len(rows0)//2 for rows0 in out.values())
    return out,sources,dict(result=res,gate=GATE,admitted=res['fit']['groups']>=GATE[0] and res['held']['groups']>=GATE[1],
             parent_train_seal=parent['seal'],scope='New authored signed variants, real TRAIN table groups, exact table-disjoint split; no official DEV/TEST use and no outside review.')

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,pack(a.source)[2])
