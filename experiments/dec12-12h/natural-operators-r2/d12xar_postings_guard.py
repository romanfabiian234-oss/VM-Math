"""Experimental opt-in compact chart with a dense singleton tie fallback.
No text or answer cache is serialized. Use only trusted in-memory weights.
"""
import math
import d12xar_postings as M
from d12a_projection_runtime import execute_all
K=M.K;U=M.U;B=M.B;H=M.H;N=M.N;np=M.np;torch=M.torch
# Policy, NOT a uniform error bound for new inputs.
EMPIRICAL_MARGIN=1.e-5
def dense_output(p,features):
    """Recover the original single-query K.kernel matrix, not cached answers.
    It may be expensive: the first prior can use over a GB temporarily.
    """
    m=len(p.lookup);n=p.n
    if not m:raise ValueError('empty shared vocabulary not supported')
    if (n+1)*m>75_000_000 or n>2100:raise ValueError('outside dense reference budget')
    a=torch.zeros((n+1,m),dtype=torch.float64)
    shape=a.numpy();roots=np.array([math.sqrt(k)for k in range(256)])
    for q,j in p.lookup.items():
        left=int(p.ptr[j]);right=int(p.ptr[j+1]);weight={'all':.85,'goal':1.25,'tail':.65}[q[0]]
        factor=math.sqrt(1+math.log((1+n)/(1+right-left)))
        # Preserve the original multiplication order, not idf * sqrt(m).
        rows=p.rows[left:right];tf=p.tf[left:right]
        shape[rows,j]=(weight*roots[tf])*factor
        if q in features:shape[-1,j]=weight*math.sqrt(features[q])*factor
    x=torch.nn.functional.normalize(a)
    k=x@x.T
    out=(.8*k+.2*k.square())[n:,:n]@torch.from_numpy(p.w)+torch.from_numpy(p.b)
    return out[0].numpy()
@torch.inference_mode()
def dense(t,x,state):
    geo,priors,coef=state
    score=H.heterogeneous([(t,x)],*geo)['primary'][0]
    features=K.feat(t)
    end,joint=[dense_output(p,features)for p in priors]
    bank=dict(endpoint=end[None,:],joint=joint[None,:])
    return score+N.design(len(x),bank,0,'candidate')@coef
def guarded(x,z,reference):
    """Return ((plan,answer),fallback). Treat even alias ties conservatively."""
    Bn=len(B.lattice(len(x)))
    if z.shape!=(Bn,)or not np.isfinite(z).all():raise ValueError('score vector')
    _,ok=execute_all(x)
    second,first=np.partition(z[ok],-2)[-2:]
    fallback=bool(first-second<=EMPIRICAL_MARGIN)
    if fallback:z=reference()
    return U.decode(x,z[None,:]),fallback
def inspect(text,state):
    """Strict singleton. Returns None outside the literal grammar."""
    try:_,(t,x)=U.normalize(text)
    except ValueError:return None
    if not 3<=len(x)<=6:return None
    z=M.logits([(t,x)],*state)[0]
    return guarded(x,z,lambda:dense(t,x,state))
def solve(text,state):
    out=inspect(text,state)
    return out[0]if out is not None else None
