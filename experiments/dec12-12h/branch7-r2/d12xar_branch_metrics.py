"""Evaluate fixed Branch7 choices from frozen logit arrays, reference and visible training records."""
import numpy as np
from collections import defaultdict
import d12xar_branch_data as D
METHODS=('rank','matrix','lexical','op','win','literal','true','false','closure','granted')
def gauge(params,ref):
    v=params['ord'].tolist();slopes=params['slope'].tolist();ties=params['tie'].tolist()
    if len(set(v))!=7 or not all(slopes)or not all(ties):return 'ambiguous'
    rank,ops=ref
    learned=tuple(sorted(v).index(q)for q in v)
    for sign in (1,-1):
        expected=rank if sign==1 else tuple(6-k for k in rank)
        if learned==expected and all(sign*d*a>0 and (b>0)==flag for(d,flag),a,b in zip(ops,slopes,ties,strict=True)):
            return 'matched'if sign==1 else 'reversed'
    return 'different'
def assess(seed,code,train,panels,logits,rank_parameters):
    seen,closure=D.induce(train,code.execute)
    ctr,ratio=D.controls(seen);ref=D.secret(seed);order=ref[0]
    assert all(v==D.predicate(ref,a,b,k)for(k,a,b),v in closure.items())
    reports={a:{}for a in METHODS}
    omitted=sorted(set(D.ALL)-set(D.public(seed)))
    for name,prompts in panels.items():
        cells=[(op,code.execute(x),code.execute(y))for op,x,y,_,__ in prompts]
        oracle=np.array([D.predicate(ref,a,b,k)for k,a,b in cells])
        labels=np.array([D.label(seed,x)for x in prompts])
        payload=np.array([x[-2:]for x in prompts])
        assert np.array_equal(labels,np.where(oracle,payload[:,0],payload[:,1]))
        distance=np.array([abs(order[a]-order[b])for k,a,b in cells])
        harsh=np.array([(ratio[k,a]-ratio[k,b])*(1 if v else -1)<0 for(k,a,b),v in zip(cells,oracle,strict=True)])
        edges=np.array([omitted.index(tuple(sorted((a,b))))if tuple(sorted((a,b)))in omitted else -1 for k,a,b in cells])
        for arm in METHODS:
            if arm in METHODS[:4]:
                z=logits[arm+'__'+name];assert np.isfinite(z).all()
                decision=z>0
            elif arm=='granted':decision=oracle
            elif arm=='closure':decision=np.array([closure[c]for c in cells])
            else:decision=np.array([ctr[c][arm]for c in cells])
            answers=np.where(decision,payload[:,0],payload[:,1])
            correct=answers==labels
            count=lambda cond:[int(sum(correct&cond)),int(sum(cond))]
            r=dict(n=len(labels),correct=int(correct.sum()),long=count(distance>=3),strict_reversal=count(harsh&(distance>=3)))
            if name!='direct':
                r.update(pairs=len(correct)//2,complete=int(sum(correct[::2]&correct[1::2])))
            if name.startswith('novel'):
                r.update(by_distance={str(d):count(distance==d)for d in range(2,7)},by_edge=[count(edges==j)for j in range(11)])
            reports[arm][name]=r
    p=reports['rank'];mode=gauge(rank_parameters,ref)
    checks=dict(gauge=mode in ('matched','reversed'),direct=p['direct']['correct']==196 and bool(np.all(logits['rank__direct']!=0)),
        all_panels=all(100*r['correct']>=95*r['n']for r in p.values()),
        complete=all(100*r['complete']>=95*r['pairs']for r in p.values()if 'pairs'in r),
        edges=all(100*h>=95*n>0 for k in ('novel3','novel6')for h,n in p[k]['by_edge']),
        distances=all(100*h>=95*n>0 for k in ('novel3','novel6')for h,n in p[k]['by_distance'].values()),
        normalized_reversals=all(p[k]['strict_reversal'][0]==p[k]['strict_reversal'][1]>0 for k in ('novel3','novel6')))
    margins={}
    for name,data in reports.items():
        n=sum(p[k]['long'][1]for k in ('novel3','novel6'))
        delta=sum(p[k]['long'][0]-data[k]['long'][0]for k in ('novel3','novel6'))
        margins[name]=[delta,n]
        if name in ('closure','granted'):checks[name]=all(p[k]['correct']==v['correct']for k,v in data.items())
        elif name!='rank':checks[name]=100*delta>=(5 if name=='win'else 15)*n
    return dict(seed=seed,gauge=mode,checks=checks,passed=all(checks.values()),margins=margins,methods=reports)
