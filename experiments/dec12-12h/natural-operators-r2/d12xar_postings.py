"""Signed-integer, physical-only nested scorer. Experimental.
No fitting, no answer/origin access, no TEST and no text/profile export.
Serialize weights and derived support privately; feature keys may contain
short training-language fragments. Avoid untrusted model archives.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json,math
import d12xar_nested_tilt as N
K=N.K;P=K.P;C=N.C;U=N.U;B=N.B;H=N.H;torch=N.torch;np=N.np
class Postings:
    """Exact-count index for square-root term counts, cosine polynomial.
    No data-dependent pruning: term frequency threshold is unchanged.
    """
    def __init__(self,texts,w,b):
        self.n=n=len(texts)
        if not 1<=n<=65535 or w.shape[0]!=n or w.shape[1:]!=b.shape:raise ValueError('support dimension')
        self.w=w;self.b=b
        features=[K.feat(t)for t in texts]
        freq=Counter(q for row in features for q in row)
        keys=sorted(q for q,v in freq.items()if v>=2)
        self.lookup=ix={q:j for j,q in enumerate(keys)}
        df=np.array([freq[q]for q in keys],np.uint64)
        if not len(df)or int(df.sum())>=2**31:raise ValueError('index domain')
        self.ptr=ptr=np.r_[0,df.cumsum()].astype(np.int32)
        self.rows=np.empty(int(ptr[-1]),np.uint16);self.tf=np.empty(int(ptr[-1]),np.uint8)
        self.idf=np.asarray([{'all':.85,'goal':1.25,'tail':.65}[q[0]]*
                math.sqrt(1+math.log((1+n)/(1+freq[q])))for q in keys])
        self.inv=np.empty(n)
        used=ptr[:-1].copy()
        for i,row in enumerate(features):
            norm2=0.
            for q,m in row.items():
                j=ix.get(q)
                if j is None:continue
                if not 0<m<=255:raise ValueError('training feature count')
                loc=used[j];self.rows[loc]=i;self.tf[loc]=m;used[j]+=1
                norm2+=self.idf[j]**2*m
            self.inv[i]=1/max(1.e-12,math.sqrt(norm2))
        assert np.array_equal(used,ptr[1:])
        self.root=np.sqrt(np.arange(256,dtype=np.float64))
    def arrays(self):
        return dict(w=self.w,b=self.b,rows=self.rows,ptr=self.ptr,tf=self.tf,idf=self.idf,inv=self.inv,root=self.root,
            keys=np.frombuffer(json.dumps(list(self.lookup),separators=(',',':')).encode(),np.uint8))
    def query(self,features):
        items=[(self.lookup[q],m)for q,m in features.items()if q in self.lookup]
        if not items:return np.array([],dtype=np.int64),np.array([],dtype=np.float64)
        ids,counts=np.array(items,dtype=np.int64).T
        weights=self.idf[ids]*np.sqrt(counts)
        return ids,weights/max(np.linalg.norm(weights),1.e-12)
    def similarity(self,features):
        ids,weights=self.query(features)
        if not len(ids):return np.zeros(self.n)
        # One vector of posting positions instead of Python iteration per
        # support. Count terms are exactly representable; scaling may differ
        # at floating-point roundoff from the original dense implementation.
        starts=self.ptr[ids]
        widths=self.ptr[ids+1]-starts
        end=widths.cumsum()
        take=np.arange(end[-1])+np.repeat(starts+widths-end,widths)
        coeff=np.repeat(weights*self.idf[ids],widths)*self.root[self.tf[take]]
        return np.bincount(self.rows[take],coeff,minlength=self.n)*self.inv
    def output(self,features):
        k=self.similarity(features)
        return (.8*k+.2*k*k)@self.w+self.b
def anonymous(t):
    # Only unit equality, exponents and membership in the goal matter.
    # Preserve None vs known dimensionless (), and absence of the goal.
    dims,goal,asked=P.bind(t,'typed');ids={}
    frame=tuple(None if s is None else tuple(sorted((ids.setdefault(a,len(ids)),b)for a,b in s))for s in dims)
    return frame,frozenset(ids[a]for a in goal if a in ids),asked
def typed_core(frame,goal,asked):
    data=np.asarray([P.features(frame,goal,asked,p)for p in B.lattice(len(frame))],np.uint8)
    data.flags.writeable=False
    return data
# Cache only anonymous signatures for the frequent smaller arities. Upper
# bound on array payload 128 * 576 * 32 bytes. No prompt, answer, weights.
cached=lru_cache(maxsize=128)(typed_core)
def typed(t):
    d,g,a=anonymous(t)
    return (cached if len(d)<=4 else typed_core)(d,g,a)
@lru_cache(maxsize=4)
def table(n):
    idx=torch.tensor(list(combinations(range(n),2)))
    i,j=idx.T
    return i,j,torch.cat([i,j]),torch.cat([j,i]),C.incidence(n),U.indices(n)
def grouped(ts,language):
    """Compute the quantity representation once, reuse in all three heads."""
    n=ts[0].count('<n>');weights,edge,models=language
    i,j,ii,jj,maps,(pair,labels,flags)=table(n)
    d,x,a=map(lambda v:torch.tensor(np.asarray(v,np.float64)),zip(*(U.cue(t,'bound')for t in ts)))
    structure=torch.from_numpy(np.stack([typed(t)for t in ts]))
    w=weights['typed']
    base=U.G.forward((d,x,a),w[:3],n).numpy()
    geometry=base+structure.double().numpy()@w[3].numpy()
    edges=torch.cat((d[:,None].expand(-1,len(i),-1),x[:,i],x[:,j],a[:,i*n+j],a[:,j*n+i]),-1).numpy()
    r=edges@edge
    op=r[:,:,:6]-np.logaddexp.reduce(r[:,:,:6],axis=-1)[:,:,None]
    direct=r[:,:,6:]-np.logaddexp.reduce(r[:,:,6:],axis=-1)[:,:,None]
    score=(op[:,pair,labels]+direct[:,pair,flags]).sum(2)
    held=d.float(),x.float(),a[:,ii*n+jj].float(),ii,jj
    q=structure.float()
    graphs=[C.chart(net,*net(*held),maps,q).double().numpy()for net in models]
    mean=np.mean(graphs,axis=0)
    return [U.standard(u)+U.standard(v)+U.standard(w)for u,v,w in zip(geometry,score,mean)]
def augment(z,t,post,coefs):
    a,b=post;features=K.feat(t)
    end=a.output(features);joint=b.output(features)
    state={'endpoint':end[None,:],'joint':joint[None,:]}
    return z+N.design(t.count('<n>'),state,0,'candidate')@coefs
@torch.inference_mode()
def logits(view,language,post,coefs):
    result=[None]*len(view);buckets=defaultdict(list)
    for i,(t,x)in enumerate(view):
        B.validate(t,x)
        buckets[len(x)].append(i)
    for n,idx in buckets.items():
        ts=[view[i][0]for i in idx]
        for i,t,z in zip(idx,ts,grouped(ts,language),strict=True):
            result[i]=augment(z,t,post,coefs)
    return result
def solve(text,state):
    try:_,(t,x)=U.normalize(text)
    except ValueError:return None
    if not 3<=len(x)<=6:return None
    z=logits([(t,x)],*state)[0]
    return U.decode(x,z[None,:])

