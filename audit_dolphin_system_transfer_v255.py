"""Scope cross-source exact two-equation transfer against authored bound inputs."""
import argparse,json
from collections import Counter,defaultdict
from hashlib import sha256
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile
from audit_kushman_literal_system_v253 import canon,offsets,shape,SHA,PREFIX,affine,alignment,parse,solve
from experiment_queue import atomic
def build(src):
 assert sha256(src.read_bytes()).hexdigest()==SHA
 with ZipFile(src) as z:
    source=json.loads(z.read(PREFIX+'dolphin_t2_final.json'),parse_float=Decimal)
    seen={canon(r['sQuestion']) for f in ('kushman.json','draw.json') for r in json.loads(z.read(PREFIX+f))}
    fold=[set(map(int,z.read(PREFIX+f'dolphin-t2-fold-new-{i}.txt').split())) for i in range(5)]
 indexed={}
 for j,fi in enumerate(fold):
    for i in fi:
        if i in indexed:indexed[i]=None
        else:indexed[i]=j
 c=Counter();by=defaultdict(list)
 for r in source:
    c['rows']+=1;key=canon(r['sQuestion'])
    if key in seen:c['duplicate_or_prior']+=1;continue
    seen.add(key)
    try:
        vals=alignment(r);eqs=[parse(x) for x in r['Template']]
        gold=sorted(Fraction(v) for v in r['lSolutions'])
        observed=sorted(solve(eqs,vals))
        if gold!=observed or len(observed)!=2:continue
        c['anchored_two_output']+=1
        coeff=[tuple(f-g for f,g in zip(affine(a,vals),affine(b,vals))) for a,b in eqs]
        n,a,b,x=shape(coeff,r,vals);physical=offsets(r,vals)
    except (ValueError,KeyError,TypeError,SyntaxError,ZeroDivisionError):continue
    p=(physical[n],*sorted([physical[a],physical[b]]),physical[x])
    c['four_role']+=1
    by[str(indexed.get(r['iIndex']))].append((r['iIndex'],p,list(map(str,observed))))
 return dict(admitted=c['four_role']>=25,counts=dict(c),fold_support={k:len(v) for k,v in by.items()},
    seal=sha256(json.dumps(dict(by),separators=(',',':')).encode()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args();atomic(a.out,build(a.source))
