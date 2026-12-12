"""Metrics extracted without changing their bodies from the frozen evaluator."""
import numpy as np
from collections import defaultdict
import d12xar_bridge_model as M
C=M.C
def fixed(dest,maps):
    T=np.array(list(dest.values),dtype=np.int64).reshape(3,7,7)
    a=np.zeros((3,7,7,7))
    for m in maps:
        for i in C.N:
            for j in C.N:
                a[np.arange(3),i,j,T[:,m[i],m[j]]]+=1/len(maps)
    return a
def evaluate(dest,views,raw,law,k):
    add=C.operations(dest)['plus'];op=C.operations(dest)
    assert np.max(np.abs(raw.sum(-1)-1))<1e-10
    out={};preds={}
    for name,view in views.items():
        groups=defaultdict(list);point=[]
        for i,j,o,r in view:
            xs=(i,j,o,r)
            p=M.dist(dest,add,raw,xs);ref=M.dist(dest,add,law,xs)
            pset=M.credible95(p);gset=frozenset(np.flatnonzero(ref>0))
            mode=dest.transition(int(np.argmax(raw[o-7,i,j])),r,add)
            tv=float(.5*np.abs(p-ref).sum())
            assert len(gset)==(1 if k=='full'or o==op['minus']else 7 if o==op['plus']else 4)
            point.append(mode)
            groups[o].append((mode,pset,gset,tv))
        preds[name]=point
        def metrics(rows):
            return dict(n=len(rows),point_correct=sum(len(g)==1 and m in g for m,p,g,t in rows),
                certain_cases=sum(len(g)==1 for m,p,g,t in rows),set_exact=sum(p==g for m,p,g,t in rows),
                accepted=sum(len(p)==1 for m,p,g,t in rows),safe_accepted=sum(len(p)==1 and p==g for m,p,g,t in rows),
                maxTV=max(t for m,p,g,t in rows),meanTV=sum(t for m,p,g,t in rows)/len(rows))
        if name.startswith('novel')or name=='diagonal':
            out[name]={n:metrics(groups[o])for n,o in op.items()}
        else:
            out[name]=metrics(groups[op['minus']])
            assert len(point)==252
            out[name]['complete_pairs']=sum(all(m in g for m,p,g,t in groups[op['minus']][i:i+2])for i in range(0,252,2))
    assert preds['effect']==preds['effect_renamed']and preds['neutral']==preds['neutral_renamed']
    assert views['effect']==views['effect_renamed']and views['neutral']==views['neutral_renamed']
    return out
def full_gate(sc):
    a=sc['permutation'];d=a['scores']
    base=('template','identity','isomorphism')
    main=('novel6','novel10')
    def point(u,v):return sum(x['point_correct'] for x in sc[u]['scores'][v].values())
    primary=bool(a['unique_MAP_true']and a['single_mode_correct']==7 and
        all(x['point_correct']>=.98*x['n']for v in main for x in d[v].values())and
        min(d[u]['complete_pairs']for u in ('effect','neutral'))>=.95*126 and
        all(point('permutation',n)-max(point(b,n)for b in base)>=.20*588 for n in main))
    return dict(identified=primary,bijectivity_credit=primary and
        all(point('permutation',n)-point('independent',n)>=.05*588 for n in main))
def cal_gate(sc):
    checks={}
    for name,v in sc.items():
        score=v['scores']
        rows=[(f,t)for group in ('novel6','novel10')for f,t in score[group].items()]
        checks[name]=dict(
            unanimous_coverage=all(x['safe_accepted']>=.98*x['n']for op,x in rows if op=='minus'),
            abstains=all(x['accepted']==0 for op,x in rows if op!='minus'),
            exact_sets=all(x['set_exact']>=.95*x['n']for op,x in rows),maxTV=all(x['maxTV']<=.05 for op,x in rows))
    return checks

