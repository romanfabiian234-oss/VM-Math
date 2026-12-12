"""Strict two-slot masked representation diagnostics. No labels, values,
model weights or training examples are needed. A different representation
allows but does not prove a correct prediction; a hash collision is checked
with exact equality in compare() before returning a positive identity."""
import hashlib
import torch
import d12xa_reference as R
S=R.S
def tensors(text):
    _,(t,ns)=S.U.normalize(text)
    if len(ns)!=2:raise ValueError('two visible unsigned quantities required')
    x=S.tensor([(t,)],False)
    old=(*x[0],*x[1:])
    return ns,old,R.pack([(t,)],'aligned')
def _digest(rows):
    h=hashlib.sha256()
    for v in rows:
        h.update(repr((tuple(v.shape),str(v.dtype))).encode())
        h.update(v.numpy().tobytes(order='C'))
    return h.hexdigest()
def features(text):
    try:ns,old,new=tensors(text)
    except ValueError:return None
    return _digest(old),_digest((*old,new))
def compare(a,b):
    na,x,u=tensors(a);nb,y,v=tensors(b)
    legacy=all(torch.equal(i,j)for i,j in zip(x,y,strict=True))
    aligned=legacy and torch.equal(u,v)
    return dict(same_numbers=na==nb,legacy_equal=legacy,aligned_equal=aligned)
def witness(a,b,first,second):
    # first,second are (family,plan). Nonzero target-logit response to a
    # single unit coefficient change; no response-to-answer claim.
    na,_,x=tensors(a);nb,_,y=tensors(b)
    if na!=nb:raise ValueError('expected identical literals')
    indices=[S.SPACE.index((h,tuple(p)))for h,p in (first,second)]
    table=R.contrasts().T.reshape(-1,2,17)
    delta=(x[0]-y[0]).T@(table[indices[0]]-table[indices[1]])
    if not delta.ne(0).any():return None
    i,j=divmod(int(delta.abs().argmax()),17)
    w=torch.zeros_like(delta);w[i,j]=1.
    z=R.residual(w,torch.cat((x,y)))
    change=float(z[0,indices[0]]-z[0,indices[1]]-z[1,indices[0]]+z[1,indices[1]])
    if abs(change)<1e-12:raise ArithmeticError('missing witness')
    return i,j,change
