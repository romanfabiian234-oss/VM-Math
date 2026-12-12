"""Explicit opt-in projections of the VM-Math two-action research candidate.

Default: exact signed integer arithmetic. Nonnegative final values are a
caller-supplied domain constraint, never inferred from problem wording. A
successful arithmetic check does NOT certify the interpretation of the text.
"""
import argparse, hashlib, json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import d12a_broad_package as core

DOMAINS=('integer','nonnegative_final')
POOLING=('path','function')

@lru_cache(maxsize=4)
def _index(n):
    if n not in (3,4,5,6):
        raise ValueError('bad arity')
    grid=np.asarray(core.lattice(n),dtype=np.int64).T.copy()
    labels=np.empty(grid.shape[1],dtype=np.int64)
    for i,locations in enumerate(core.eqs(n).values()):
        labels[locations]=i
    labels.setflags(write=False); grid.setflags(write=False)
    return grid,labels


def _calc(a,u,b):
    # Absolute operand bound 999999, exactly two actions, no register reuse.
    # Even the largest product < 10**18, so signed int64 is exact here.
    den=np.where(b==0,1,b)
    valid=(u!=3)|((b!=0)&(a%den==0))
    values=np.select((u==0,u==1,u==2),(a+b,a-b,a*b),default=a//den)
    return values,valid


def execute_all(ns):
    if not 3<=len(ns)<=6 or any(type(x) is not int or not 0<=x<=999999 for x in ns):
        raise ValueError('expected three to six unsigned physical or implicit slots <= 999999')
    grid,_=_index(len(ns)); i,j,k,u,v=grid
    x=np.asarray(ns,dtype=np.int64)
    mid,a=_calc(x[i],u,x[j])
    left=np.where(v>=4,x[k],mid);right=np.where(v>=4,mid,x[k])
    final,b=_calc(left,np.where(v==4,1,np.where(v==5,3,v)),right)
    return final,a&b


def _policy(domain,pooling):
    if domain not in DOMAINS or pooling not in POOLING:
        raise ValueError('unknown support or aggregation policy')


def decode(ns,z,domain='integer',pooling='path'):
    """Probability mixture, not an arithmetic mean of logits or a vote."""
    _policy(domain,pooling)
    _,labels=_index(len(ns))
    arr=np.asarray(z,dtype=np.float64)
    if arr.ndim!=2 or not arr.shape[0] or arr.shape[1]!=len(labels) or not np.isfinite(arr).all():
        raise ValueError('invalid scores')
    values,ok=execute_all(ns)
    if domain=='nonnegative_final':
        ok&=values>=0
    legal=np.where(ok[None,:],arr,-np.inf)
    weights=np.exp(legal-legal.max(1,keepdims=True))
    if pooling=='path' and len(arr)==1:
        idx=int(legal[0].argmax())
    else:
        mass=(weights/weights.sum(1,keepdims=True)).mean(0)
        if pooling=='function':
            best=np.bincount(labels,mass).argmax()
            mass=np.where(labels==best,mass,-1.)
        idx=int(mass.argmax())
    plan=core.lattice(len(ns))[idx]
    answer=int(values[idx])
    if not ok[idx] or core.runplan(ns,plan)!=answer:
        raise ArithmeticError('arithmetic replay mismatch')
    return plan,answer


@torch.inference_mode()
def logits(models,view):
    """No annotations or targets cross this interface. One vocabulary per ensemble."""
    if not models or not view or len(view)>128:
        raise ValueError('empty model list or invalid batch')
    v=models[0].v
    if any(m.v!=v for m in models):
        raise ValueError('incompatible vocabulary')
    for t,ns in view:
        if len(ns)==2:
            core.validate(t+('<n>',),ns+(1,))
        else:
            core.validate(t,ns)
    rows=[(t,None,ns,None,None) for t,ns in view]
    enc=core.tensorize(rows,v);grid=core.lattice_targets(rows)
    idx=list(range(len(rows)))
    stack=torch.stack([core.score(m.eval()(*enc),grid,idx)[0] for m in models]).numpy()
    items=[]
    for i,(t,ns) in enumerate(view):
        h=core.lexical(t) if len(ns)==2 else None
        values=ns+(h,) if h is not None else ns
        items.append((h,values,stack[:,i,:len(core.lattice(len(values)))]))
    return items


def predict(models,text,*,domain='integer',pooling='path'):
    _policy(domain,pooling)
    try:
        parsed=core.parse_extended(text)
    except ValueError as e:
        return dict(status='abstain',reason=str(e))
    (atom,ns,z),=logits(models,[parsed])
    p,y=decode(ns,z,domain,pooling)
    return dict(status='research_candidate',domain=domain,pooling=pooling,models=len(models),
                implicit_atom=atom,slots=ns,plan=p,checked_integer_answer=y)


def benchmark(models,test,*,domain='integer',pooling='path'):
    _policy(domain,pooling)
    pin='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
    buf=test.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=pin:
        raise ValueError('test pin mismatch')
    lines=buf.splitlines();index=[];view=[]
    for i,line in enumerate(lines):
        try:parsed=core.parse_extended(json.loads(line)['question'])
        except ValueError:continue
        index.append(i);view.append(parsed)
    predicted=[]
    for start in range(0,len(view),32):
        for _,ns,z in logits(models,view[start:start+32]):
            predicted.append(decode(ns,z,domain,pooling)[1])
    labels=[core.final(json.loads(lines[i])['answer']) for i in index]
    correct=sum(a==b for a,b in zip(predicted,labels,strict=True))
    return dict(total=len(lines),answered=len(index),numeric_correct=correct,models=len(models),
                domain=domain,pooling=pooling,negative_targets_in_scope=sum(x<0 for x in labels),
                note='Numeric match only. If enabled, nonnegative_final is an assumption about this application; signed answers will fail.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--domain',choices=DOMAINS,default='integer')
    p.add_argument('--pooling',choices=POOLING,default='path')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prompt');g.add_argument('--test',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    ms=[core.Virtual.from_archive(Path(fname).read_bytes(),sig) for fname,sig in args.model]
    result=(benchmark(ms,args.test,domain=args.domain,pooling=args.pooling) if args.test else
            predict(ms,args.prompt,domain=args.domain,pooling=args.pooling))
    print(json.dumps(result,sort_keys=True))
