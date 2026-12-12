"""Third-party TRAIN ingest for a contextual action study.

Use only additional first actions from the pinned upstream TRAIN. Keep
confirmed primary labels, original fold assignments and auxiliary rows.
Remove additions colliding (including source-neighbor 4-grams) with *any*
prior text, without reference to their score. A validated numeric trace
need not be a correct semantic interpretation; model controls check that.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import random,json,argparse
import d12xar_chart_check_v2 as V
W=V.modules();B=W.B;U=W.U
def corpus(src):
    T,A,L=U.read(src);f,g,base=U.groups(T,A)
    prior={r[0]for r in T+A}
    extra,_=B.auxiliary(src,prior)
    strict=set();counts=Counter()
    for item in B.raw(src,'train'):
        try:_,(t,x)=U.normalize(item['question'])
        except ValueError:continue
        strict.add((t,x))
    freq=Counter(w for r in T for w in set(r[0]))
    def gram(t):
        x=['?'if freq[w]<9 else w for w in t]
        return set(zip(x,x[1:],x[2:],x[3:]))
    old=[gram(r[0])for r in T+A]
    def near(x,y):
        if min(len(x),len(y))<.68*max(len(x),len(y)):return False
        m=len(x&y)
        return m>=.68*(len(x)+len(y)-m)
    X=[]
    for r in extra:
        t,(i,j,u),ns,depth=r;counts['raw_extra']+=1
        assert t not in prior and B.calc(ns[i],u,ns[j])is not None
        if (t,ns)not in strict:counts['unsupported_literal']+=1;continue
        grams=gram(t)
        if any(near(grams,other)for other in old):
            counts['excluded_neighbor']+=1;continue
        X.append(r)
    assert len(X)==len({r[0]for r in X})
    assert not {r[0]for r in X}&prior
    physical=[r for r in T if r[4]is None];main=[j for r,j in zip(T,f)if r[4]is None]
    counts['physical']=len(physical);counts['preexisting_auxiliary']=len(A);counts['usable_extra']=len(X)
    aux=[(t,p[0],ns,len(p))for t,p,ns,y in A]
    for t,(i,j,u),x,d in aux+X:
        assert i!=j and max(i,j)<len(x)<=6 and min(i,j)>=0 and 0<=u<=3
    report=dict(route='extra_raw_action_sources',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        counts=counts,group_meta=base,folds=Counter(main),extra_slots=Counter(len(r[2])for r in X),
        extra_ops=Counter(r[1][2]for r in X),extra_depth=Counter(r[3]for r in X),
        fingerprint=B.fingerprint([T,A,L and len(L),X,f,g]),max_length=max(len(r[0])for r in physical+aux+X),
        limits='Official exposed TRAIN, no held data. Original folds retained. Only auxiliary first-action labels use X. Input digit validity via existing strict front-end, not general semantic provenance. 4-gram Jaccard >=.68 under original rare-word proxy excluded against every prior primary/auxiliary text.')
    return T,A,L,f,g,X,report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True);p.add_argument('--train',type=Path,required=True)
    a=p.parse_args();r=corpus(a.train)[-1]
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2)
