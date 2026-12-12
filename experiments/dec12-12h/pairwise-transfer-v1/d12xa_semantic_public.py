"""VM-Math two-slot role chart, private-label-free research code.
Train on independently reviewed examples supplied by the caller. Each two-slot row
is (masked_tokens, equivalent_lifted_plans, visible_pair, integer_answer, family).
Family 0 or 1 is a copied operand; 2/3/4/7/12/60 is an actual fixed atom. Multiple
representations must agree on the complete partial function, not only the answer.
Physical auxiliary rows are (tokens, plan, visible, answer, None) as in the
quantity-frame package. No raw traces, review labels, benchmark selection logic,
or weights are included. Caller must keep all held stories and near-duplicates
out of both training inputs. Arithmetic validation does NOT verify language.
"""
from collections import Counter
from itertools import product
from functools import lru_cache
import numpy as np
import torch
import d12xa_units_public as U
import d12xa_virtual_public as F
import d12xa_propagation_public as P
import d12xa_virtual_classes as V
from d12a_projection_runtime import execute_all
B=U.B
STEPS=144
PLANS=B.lattice(3)
SPACE=tuple(product(V.FAMILIES,PLANS))
LABELS=np.array([V.key(h,p)for h,p in SPACE])
SUPPORT=torch.as_tensor(-np.log(np.bincount(LABELS)[LABELS]),dtype=torch.float64).reshape(1,8,144)
@lru_cache(maxsize=1024)
def frame(t):
    if t.count('<n>')!=2:raise ValueError('expected two')
    views=[];maps=[]
    ds,goal,asked=P.bind(t,'typed')
    for src in range(3):
        if src<2:
            d,x,r=U.cue(t,'bound')
            order=(0,1,src)
            dim=(*ds,ds[src])
        else:
            z,perm=F.rewrite(t,'anchor')
            d,x,r=U.cue(z,'bound')
            order=tuple(perm.index(i)for i in range(3))
            dim0,_,_=P.bind(z,'typed');dim=tuple(dim0[j]for j in order)
        assert len(x)==3 and len(r)==9
        nodes=[x[k]+[i==2,src==i,src<2 and src==i]for i,k in enumerate(order)]
        links=[]
        for i,j in product(range(3),repeat=2):
            a,b=order[i],order[j]
            links.append(r[a*3+b]+[i!=j and a==b,i==2,j==2])
        views.append((d+[src==0,src==1,src==2],nodes,links))
        maps.append([P.features(dim,goal,asked,p)for p in PLANS])
    h,k,tag,_=F.propose(t)
    cues=[int(c==h)for c in B.ATOMS]+[k is not None]+[tag==v for v in ('calendar','container','multiple','fraction','word','uncued')]
    cues.extend(bool(set(t)&set(B.KEYWORDS[v].split()))for v in B.ATOMS)
    doc,nodes,edges=U.cue(t,'bound')
    cue=doc+nodes[0]+nodes[1]+edges[1]+cues
    return views,maps,cue
def tensor(rows,supervised=True):
    allviews=[];maps=[];cue=[];types=[];targets=[]
    for r in rows:
        views,m,c=frame(r[0]);allviews+=views;maps+=m;cue.append(c)
        if supervised:
            h=r[4];label=V.key(h,r[1][0]);types.append(V.FAMILIES.index(h))
            targets.append(LABELS==label)
    cast=lambda x:torch.tensor(np.asarray(x,dtype=np.float64),dtype=torch.float64)
    data=tuple(cast(v)for v in zip(*allviews))
    return data,cast(maps),cast(cue),torch.tensor(types,dtype=torch.long),torch.tensor(np.array(targets),dtype=torch.bool)
def aux_pack(rows):
    X=[];Y=[];Q=[]
    for t,p,ns,y,h in rows:
        assert h is None
        d,x,r=U.cue(t,'bound')
        n=len(ns)
        X.append((d+[0]*3,[a+[0]*3 for a in x],[b+[0]*3 for b in r]))
        q=np.zeros(len(B.lattice(n)),dtype=bool);q[B.eqs(n)[B.ext.key(p)]]=True
        Y.append(q);Q.append(P.matrix(t,'typed'))
    pack=[]
    for n in sorted(set(len(r[2])for r in rows)):
        ids=[i for i,r in enumerate(rows)if len(r[2])==n]
        data=tuple(torch.tensor(np.array(v),dtype=torch.float64)for v in zip(*(X[i]for i in ids)))
        pack.append((n,data,torch.tensor(np.stack([Q[i]for i in ids])),torch.tensor(np.stack([Y[i]for i in ids]))))
    return pack
def initialize(tensors):
    x,_,c,*_=tensors
    return [torch.zeros(d.shape[-1],k,dtype=torch.float64,requires_grad=True)for d,k in zip(x,(24,14,10))]+[
        torch.zeros(32,dtype=torch.float64,requires_grad=True),torch.zeros(c.shape[1],8,dtype=torch.float64,requires_grad=True)]
def forward(w,pack):
    data,q,c,*_=pack
    n=c.shape[0];a=U.G.forward(data,w,3)+q@w[3]
    z=a.reshape(n,3,144);b=c@w[4]
    paths=torch.cat((z[:,:2],z[:,2:].expand(-1,6,-1)),1)
    score=(paths+b[:,:,None]+SUPPORT).reshape(n,-1)
    return score,b
def objective(w,pack,aux):
    z,roles=forward(w,pack);y,g=pack[-2:]
    main=(z.logsumexp(1)-z.masked_fill(~g,-torch.inf).logsumexp(1)).sum()
    bind=torch.nn.functional.cross_entropy(roles,y,reduction='sum')
    support=0.
    for n,x,q,truth in aux:
        p=U.G.forward(x,w,n)+q@w[3]
        support+=(p.logsumexp(1)-p.masked_fill(~truth,-torch.inf).logsumexp(1)).sum()
    return main+.35*bind+support+2*sum(m.square().sum()for m in w)
def fit(rows,extra):
    data=tensor(rows);w=initialize(data)
    optim=torch.optim.Adam(w,lr=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=.0005)
    losses=[]
    for _ in range(STEPS):
        optim.zero_grad(set_to_none=True)
        value=objective(w,data,extra)
        value.backward();assert torch.isfinite(value)
        optim.step();sched.step();losses.append(float(value.detach()))
    return [p.detach()for p in w],dict(first=losses[0],last=losses[-1],digest=B.fingerprint(losses))
def infer(w,view):
    blank=tensor([(t,)for t,ns in view],False)
    assert not blank[-2].numel() and not blank[-1].numel()
    logits,bind=forward(w,blank);out=[]
    for row,source,(t,ns)in zip(logits.numpy(),bind.numpy(),view,strict=True):
        values=[];valid=[]
        for family in V.FAMILIES:
            h=ns[family] if family<2 else family
            y,ok=execute_all(ns+(h,))
            values.extend(y);valid.extend(ok)
        valid=np.array(valid)
        # Within each bound equivalence class every plan has same definedness.
        assert np.all(np.bincount(LABELS,weights=valid)%DIFFERENT==0)
        row=np.where(valid,row,-np.inf)
        prob=np.exp(row-np.max(row));prob/=prob.sum()
        mass=np.bincount(LABELS,weights=prob)
        cid=int(mass.argmax())
        idx=int(np.where(LABELS==cid,prob,-1).argmax())
        h,p=SPACE[idx];val=V.evaluate(h,p,*ns)
        assert val==int(values[idx]) and V.key(h,p)==cid
        out.append((cid,h,val,V.FAMILIES[int(source.argmax())]))
    return out
DIFFERENT=np.bincount(LABELS)

def train(reviewed,physical):
    if not reviewed:raise ValueError('need reviewed examples')
    for t,plans,ns,y,h in reviewed:
        B.validate(t+('<n>',),ns+(1,))
        if len(ns)!=2 or not plans or type(y)is not int:raise ValueError('bad reviewed row')
        if len({V.key(h,p)for p in plans})!=1:raise ValueError('nonequivalent labels')
        if any(V.evaluate(h,p,*ns)!=y for p in plans):raise ValueError('source arithmetic mismatch')
    for t,p,ns,y,h in physical:
        B.validate(t,ns)
        if h is not None or type(y)is not int or not all(type(i)is int for i in p):raise ValueError('bad physical row')
        B.ext.validate(p)
        if B.runplan(ns,p)!=y:raise ValueError('auxiliary arithmetic mismatch')
    return fit(reviewed,aux_pack(physical))[0]
def predict_text(model,text):
    """(bound-function key, chosen source, integer result, isolated source-head prediction).
    No prediction is a proof of source intent. Reject unsupported prompts."""
    try:_,(t,ns)=U.normalize(text)
    except ValueError:return None
    if len(ns)!=2:return None
    return infer(model,[(t,ns)])[0]
