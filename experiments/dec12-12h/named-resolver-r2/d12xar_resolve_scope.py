"""Diagnostic only. Evaluate the prior fixed code restricted to guard-stable worlds.
No search, new fingerprint, predictor or data-driven selection."""
from itertools import combinations,permutations
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse,json
import d12xar_resolve_plan_v2 as R

S=('alpha','beta','gamma')
def row(x):return tuple((k,n,'one')for k,n in zip(S,x,strict=True))
def profile(i,j,code,mode):
    cmp=S[i],S[j]
    basis=R.Q.POSITIVE
    keep=[h for h,x in enumerate(basis)if x[i]<x[j]]
    obs=[tuple(v[h]for h in keep)for g,v in code]
    classes=[R.Q.algebra(g[0])for g,v in code]
    hist=Counter(sum(u!=v for u,v in zip(a,b))for a,b in combinations(obs,2))
    assert sum(hist.values())==3160
    x=[4,4,4];x[i]=2;x[j]=3
    def run(e):
        return R.solve(row(x),S,'target','one',(('lt',R.Q.P),),compare=cmp,evidence=e)
    counts=Counter()
    for h,(aliases,word)in enumerate(code):
        trials=tuple(R.Trial(row(t),'lt',v)for t,v in zip(basis,word))
        e=R.Evidence(S,'target','one',cmp,'lt',mode,0,trials,True)
        assert run(e).status=='evidence_scope_mismatch'
        partial=tuple(u if k in keep else None for k,u in enumerate(trials))
        for b in (0,1):
            result=run(R.Evidence(S,'target','one',cmp,'lt',mode,b,partial,True))
            expected={cls for cls,v in zip(classes,obs)if sum(a!=c for a,c in zip(obs[h],v))<=b}
            assert set(result.classes)==expected and result.decoded==len(expected)
            assert classes[h]in expected
            assert (result.status=='ambiguous')==(len(expected)>1)
            counts[f'clean_singleton_budget_{b}']+=int(len(expected)==1)
        # Correction guarantee against EVERY single observed-symbol substitution
        # requires min distance at least 3 from this word to any other.
        counts['class_radius_one_guarantee']+=int(all(sum(a!=b for a,b in zip(obs[h],v))>=3 for k,v in enumerate(obs)if k!=h))
    return dict(guard=cmp,mode=mode,keep=keep,distance=dict(hist),**counts)
def run():
    q=R.Q.book();f=R.F.catalog()
    a=[profile(i,j,c,mode)for i,j in permutations(range(3),2)for c,mode in ((q,'raw'),(f,'symbol'))]
    assert {len(r['keep'])for r in a}=={4,5}
    assert all(len(set(x))==3 for x in R.Q.POSITIVE)
    return dict(route='guard-stable-subsets',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
      adapter=sha256(Path(R.__file__).read_bytes()).hexdigest(),cases=a,decoded_checks=1920,full_rejections=960,
      equality_eligible_worlds=0,scope='All 80 classes; no evidence generator in solve. Probes simulated here only to test branch applicability.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');o=p.parse_args().out
    r=run()
    with o.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)

