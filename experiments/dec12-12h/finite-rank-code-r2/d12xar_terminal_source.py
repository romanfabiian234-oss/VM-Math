"""Weak terminal-operation supervision from additional official TRAIN stories.

A verified marked calculation is not a verified natural-language meaning.
The terminal coarse action ignores orientation of the second operation.
No numeric features, answers, teacher prose, API, or test set at inference.
"""
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import math,random,argparse,json
import d12xar_chart_check_v2 as V
W=V.modules();B=W.B;U=W.U;np=W.np;torch=W.torch
LAST=(0,1,2,3,1,3)
def purge(T,A):
    prior={r[0]for r in T+A}
    freq=Counter(w for r in T for w in set(r[0]))
    def grams(t):
        a=['?'if freq[w]<9 else w for w in t]
        return set(zip(a,a[1:],a[2:],a[3:]))
    cache=[grams(t)for t in prior]
    def near(t):
        g=grams(t)
        if t in prior:return True
        for h in cache:
            if 100*min(len(g),len(h))<68*max(len(g),len(h)):continue
            shared=len(g&h)
            if 100*shared>=68*(len(g)+len(h)-shared):return True
        return False
    return near
def extra(src,T,A):
    similar=purge(T,A)
    grouped=defaultdict(list);hist=Counter()
    for item in B.raw(src,'train'):
        try:_,(t,x)=U.normalize(item['question'])
        except ValueError:hist['frontend']+=1;continue
        if int(sha256(' '.join(t).encode()).hexdigest(),16)%7==0:hist['dev_reserve']+=1;continue
        if similar(t):hist['in_source_or_close']+=1;continue
        marked=B.formulas(item['answer'])
        if not marked:hist['bad_trace']+=1;continue
        a,v,b,out=marked[-1]
        assert B.calc(a,v,b)==out
        # Distinguish complete rooted trees from weak final-marker evidence.
        label,tree=B.graph(x,marked)
        category='verified_dag' if tree else label
        grouped[t].append((v,min(len(marked),4),category))
    examples=[]
    for t,bucket in grouped.items():
        if len(set(bucket))!=1:hist['conflict']+=1;continue
        hist['dedup']+=len(bucket)-1
        examples.append((t,*bucket[0]))
    assert len(examples)==len({x[0]for x in examples})
    assert not {r[0]for r in examples}&{r[0]for r in T+A}
    return examples,hist
@lru_cache(8192)
def possible(n,p):
    return frozenset(LAST[B.lattice(n)[j][4]]for j in B.eqs(n)[B.ext.key(p)])
def prepare(src):
    T,A,L=U.read(src);f,g,_=U.groups(T,A)
    X,h=extra(src,T,A)
    m=[(r[0],LAST[r[1][4]],2,'primary',k)for r,k in zip(T,f)]
    a=[(r[0],r[1][-1][2],min(len(r[1]),4),'aux',k)for r,k in zip(A,g)]
    pool=m+a;hold=[(r,k)for r,k in zip(T,f)if r[4]is None]
    assert len(hold)==409
    for train in range(3):
        assert not {r[0]for r,k in hold if k==train}&({q[0]for q in pool if q[-1]!=train}|{q[0]for q in X})
    meta=dict(route='terminal_transfer_sources',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),excluded=h,
        old_original=len(m),old_aux=len(a),extra=len(X),
        extra_by_last=Counter(v for t,v,d,s in X),extra_by_depth=Counter(d for t,v,d,s in X),
        extra_by_evidence=Counter(s for t,v,d,s in X),
        target=Counter(''.join(map(str,sorted(possible(len(x),p))))for (t,p,x,y,h),k in hold),
        universal_last=Counter(LAST[p[4]]for (t,p,x,y,h),k in hold if len(possible(len(x),p))==1),
        original_last=Counter(LAST[p[4]]for (t,p,x,y,h),k in hold),
        fingerprint=B.fingerprint([pool,X,hold]),
        limits='Exposed official TRAIN, prior folds and native dev reserve maintained. Target endpoint derived from all equivalent signed integer expressions. Full-source text-only rare-word frequencies filter extras against all original examples. The DAG tag denotes an internally consistent complete marked arithmetic graph under unique numeric routing, not semantic validation. Other extras certify the last calculation, not graph completeness.')
    return pool,X,hold,meta
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=prepare(a.train)[-1]
    with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2)
