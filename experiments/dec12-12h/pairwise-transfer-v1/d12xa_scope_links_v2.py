"""Scope intervention for identity tests. Preserve every token, feature and
literal position. Rebuild only the repeated-token channel for lexical items
inside spans containing a visible quantity. Not an automatic general parser:
a no-number clause may contain semantically critical textual references.
"""
from collections import Counter
from itertools import product
import numpy as np
import torch
import d12xa_identity_experiment as I
L=I.L;A=L.A;M=L.M;B=A.B;O=L.O
BOUNDARY=frozenset(('.', '!', '?',';'))
def marked(t):
    # Numeric support defined from raw masked input without question splits,
    # author fields or knowledge of original conditions.
    spans=[];i=0
    for j,w in enumerate(t):
        if w in BOUNDARY:spans.append((i,j+1));i=j+1
    if i<len(t):spans.append((i,len(t)))
    return tuple(j for i,z in spans if '<n>'in t[i:z]for j in range(i,z))
def channels(t,mode):
    keys=tuple(M.key(w,'ordered')for w in t)
    if mode=='full':return M._links(keys)
    scope=marked(t);active=set(scope)
    if mode=='rotate':
        # Same span count, total number of selected token positions, and n.
        active={(i+len(t)//2)%len(t)for i in active}
    if mode=='adjacent':
        active={j for j in range(len(t))if any(abs(j-i)<=5 for i,w in enumerate(t)if w=='<n>')}
    if mode not in ('scope','rotate','adjacent'):raise ValueError('mode')
    return M._links([k if i in active else None for i,k in enumerate(keys)])
def pack(ts,mode,which='all'):
    if which not in ('all','flags','edges','drop_edges'):raise ValueError('choice')
    x,h,s,ind=L.pack(ts,'full')
    for row,t in zip(ind,ts):
        left,right=channels(t,mode)
        loc=row[:len(t)]
        li,ri=torch.tensor(left),torch.tensor(right)
        rows=torch.column_stack((li,ri));flags=rows.ge(0)
        if which in ('all','flags','drop_edges'):x[loc,-10:-8]=flags.float()
        if which in ('all','edges'):h[loc,4:]=torch.where(flags,rows+loc[0],0)
        if which=='drop_edges':h[loc,4:]=0
    return x,h,s,ind
def verify(panels):
    checks=Counter()
    for k,rows in panels.items():
        ts=[r['t']for r in rows]
        data=L.pack(ts,'full');other=pack(ts,'full')
        assert all(torch.equal(x,y)for x,y in zip(data,other))
        raw,h,slot,ind=data
        for mode in ('scope','rotate','adjacent'):
            x,a,i,j=pack(ts,mode)
            assert torch.equal(raw[:,:-10],x[:,:-10]) and torch.equal(raw[:,-8:],x[:,-8:])
            assert torch.equal(h[:,:4],a[:,:4]) and torch.equal(slot,i)and torch.equal(ind,j)
            assert torch.equal(x[:,-10:-8].bool(),a[:,4:].ne(0))
            checks['preserved']+=len(ts)
        if k.startswith('balanced'):
            for raw_row,ref in zip(rows,panels['bare']):
                ids=marked(raw_row['t']);body=marked(ref['t'])
                assert [raw_row['t'][i]for i in ids]==[ref['t'][j]for j in body]
                checks['same_support']+=1
    return checks
@torch.inference_mode()
def test(models,panels,mode,which='all'):
    passes=[];values=[];by={}
    for key,rows in panels.items():
        x=pack([r['t']for r in rows],mode,which)
        p=np.mean([m(*x)[0].softmax(1).numpy()for m in models],0)
        pred=[O.output(z,r['ns'])for z,r in zip(p,rows)]
        good=np.array([int(i==r['label'])for i,r in zip(pred,rows)])
        both=good.reshape(-1,2).min(1);by[key]=dict(complete=int(both.sum()),correct=int(good.sum()))
        if key.startswith('balanced'):
            passes.append(both);values.append(pred)
    return dict(panels=by,robust=int(np.min(passes,0).sum()),invariant=int((np.array(values)==values[0]).all(0).sum()),digest=B.fingerprint(values))
def compare(progress=None):
    views=I.views();checks=verify(views)
    evidence=[];models=[]
    for seed in O.SEEDS:
        m,path=I.fit(A.records(A.TRAIN),'full',seed)
        models.append(m);evidence.append(B.fingerprint(path))
        if progress:progress(evidence)
    modes={k:test(models,views,k)for k in ('full','adjacent','rotate','scope')}
    for which in ('flags','edges','drop_edges'):modes['scope_'+which]=test(models,views,'scope',which)
    primary=modes['scope']
    passed=primary['robust']>=28 and primary['panels']['bare']['complete']==32 and primary['panels']['neutral']['complete']>=31 and all(primary['robust']>=modes[m]['robust']+8 for m in ('full','rotate'))
    return dict(route='scope_conditioned_identity',checks=checks,digests=evidence,scores=modes,passed=bool(passed),
      note='Fixed same three original unpadded trained models; only graph pointer and/or pointer-presence channels changed at inference. 32 underlying pairs, not 128. Require >=28 robust and >=+8 vs original and rotated, 32 original, >=31 neutral. Adjacent support is a competing descriptive ablation. No predictive claim outside controlled grammar.')
if __name__=='__main__':
    import json
    torch.set_num_threads(2);print(json.dumps(compare(),indent=2))
