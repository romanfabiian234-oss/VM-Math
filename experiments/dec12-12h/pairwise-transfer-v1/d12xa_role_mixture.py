"""Two-slot specialist study. Experimental, not a trusted semantic parser.
Use with d12xa_reference, d12xa_atom_order, d12xa_relation_frame and the
frozen dependencies. The caller provides arithmetic-checked reviewed rows
and a disjoint physical auxiliary pool (see d12xa_semantic_public). To match
our study, append d12xa_minimal_replay.dataset() to reviewed TRAIN only.
"""
import numpy as np
import d12xa_relation_frame as C
import d12xa_atom_order as H
import d12xa_reference as R
S=R.S;V=S.V;B=S.B
def comp_distribution(w,view,mode):
    z=(C.collect([t for t,ns in view],mode)@w).numpy()
    scores=[]
    for (t,ns),v in zip(view,z):
        ok=[V.evaluate(b,p,*ns)is not None for b,_,_,_,p,_ in C.FRAMES]
        a=np.r_[np.where(ok,v,-np.inf),0.]
        p=np.exp(a-a.max());scores.append(p/p.sum())
    return np.array(scores)
def primary(w,view):
    pack=S.tensor([(t,)for t,ns in view],False)
    z=S.forward(w,pack)[0]+R.residual(w[-1],R.pack(view,'aligned'))
    result=[]
    for (t,ns),raw in zip(view,z.numpy()):
        ok=np.concatenate([S.execute_all(ns+(ns[h]if h<2 else h,))[1]for h in V.FAMILIES])
        scores=np.where(ok,raw,-np.inf)
        p=np.exp(scores-scores.max());result.append(np.bincount(S.LABELS,weights=p/p.sum()))
    return np.array(result)
def supplement(base,pr,classes):
    out=base*pr[-1];out[list(classes)]+=pr[:-1]
    assert abs(out.sum()-1)<1e-8
    return out

def fit(tr,aux):
    w,_=R.fit(tr,S.aux_pack(aux),'aligned')
    first,_=C.fit(tr,'aligned')
    second,_=H.fit(tr,'anchored')
    return w,first,second
def infer(state,view):
    w,first,second=state
    if not view:return []
    base=primary(w,view)
    aa=comp_distribution(first,view,'aligned')
    bb=H.posterior(second,view,'anchored')
    records=[]
    for (t,ns),v,x,y in zip(view,base,aa,bb,strict=True):
        h=B.lexical(t);keys=H.keys(h)
        mass=v+supplement(v,x,C.CLASSES)+supplement(v,y,keys)
        cid=int(mass.argmax())
        # Report one mathematically equivalent representative, not proof
        # of the correct source binding or family.
        if cid in C.CLASSES:
            b,d,u,z,p,key=C.FRAMES[C.CLASSES.index(cid)]
            f=b
        elif cid in keys:f,p=h,H.TABLE[keys.index(cid)][2]
        else:f,p=S.SPACE[int(np.flatnonzero(S.LABELS==cid)[0])]
        val=V.evaluate(f,p,*ns)
        if val is None or V.key(f,p)!=cid:raise ArithmeticError('invalid route')
        records.append((cid,f,p,val))
    return records
def predict_text(state,text):
    try:_,(t,ns)=S.U.normalize(text)
    except ValueError:return None
    if len(ns)!=2:return None
    return infer(state,[(t,ns)])[0]
