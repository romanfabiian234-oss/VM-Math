"""VM-Math restricted comparison-role diagnostic. No open-domain routing.

Use ONLY after establishing the prompt requests one of the known alternatives
for base b and modifier d (physical slot order unknown):
b+(b+d), b+(b-d), b+b*d, b+b/d, b*d-b, b-b/d.
A prediction does not establish eligibility. This method DOES NOT detect
whether the prompt belongs to this class. Other valid two-number prompts
can be assigned entirely inappropriate plans. There is no application change.

Output (family, plan): family 0 or 1 repeats that visible position; plan uses
slots 0,1 and 2 in order of program indices (2 is the copy). Noninteger exact
divisions are disallowed; arithmetic is signed. See d12xa_virtual_classes.
"""
from functools import lru_cache
import torch
import numpy as np
import d12xa_scope_links_v2 as X
A=X.A;O=X.O;I=X.I;C=A.C;V=A.V
MODES=('full','adjacent','scope','lexical')
@lru_cache(maxsize=1)
def train():
    examples=A.records(A.TRAIN)
    models=[];pins=[]
    for seed in O.SEEDS:
        model,path=I.fit(examples,'full',seed)
        models.append(model);pins.append(A.B.fingerprint(path))
    return tuple(models),tuple(pins)
def parse(text):
    try:_,(t,ns)=A.S.U.normalize(text)
    except ValueError:return None
    return (t,ns)if len(ns)==2 else None
@torch.inference_mode()
def run(models,views,mode):
    if mode not in MODES:raise ValueError('unexpected mode')
    if not views:return []
    ts=[t for t,ns in views]
    if mode=='lexical':ids=[O.lexical(t)for t in ts]
    else:
        x=X.pack(ts,mode)
        scores=np.mean([m(*x)[0].softmax(1).numpy()for m in models],0)
        ids=[O.output(z,ns)for z,(t,ns)in zip(scores,views,strict=True)]
    out=[]
    for i,(_,ns)in zip(ids,views,strict=True):
        if i is None:out.append(None);continue
        b,d,u,v,p,cid=C.FRAMES[i]
        if V.evaluate(b,p,*ns)is None:out.append(None);continue
        out.append((b,p))
    return out
def factory(mode='scope'):
    if mode not in MODES:raise ValueError('unexpected mode')
    models=()if mode=='lexical'else train()[0]
    def predict(text):
        view=parse(text)
        if view is None:return None
        return run(models,[view],mode)[0]
    return predict
def batch(texts):
    texts=list(texts);models=train()[0];out={k:[None]*len(texts)for k in MODES}
    for offset in range(0,len(texts),96):
        items=[(i,v)for i in range(offset,min(offset+96,len(texts)))if (v:=parse(texts[i]))is not None]
        for k in MODES:
            result=run(models,[v for i,v in items],k)
            for (i,v),z in zip(items,result,strict=True):out[k][i]=z
    return out
