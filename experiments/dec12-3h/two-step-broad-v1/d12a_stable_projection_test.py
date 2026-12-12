"""Portable, score-only regression: no source questions, checkpoints or labels."""
from collections import Counter
import json,random,hashlib
from pathlib import Path
import numpy as np
from d12a_stable_projection import decide,runtime

def run():
    rng=random.Random(120521);stats=Counter();fixture=None
    for n in range(3,7):
        inputs=[(0,)*n,(999999,)*n,tuple((0,1,999999,2,999998,3)[:n]),tuple((999999,1,0,999998,2,3)[:n])]+[tuple(rng.choice((0,1,2,3,5,12,999998,999999))for i in range(n))for j in range(22)]
        bank=runtime.core.lattice(n);_,labels=runtime._index(n)
        for row,ns in enumerate(inputs):
            for count in (1,5):
                for kind in ('ties','ranked'):
                    z=np.zeros((count,len(bank))) if kind=='ties' else np.array([[rng.randrange(-4,5)for p in bank] for j in range(count)],dtype=np.float64)
                    if n==4 and row==1 and count==1 and kind=='ranked':
                        fixture=z
                        left,right=(3,0,1,1,0),(1,2,3,0,0)
                        lc,rc=(labels[bank.index(p)]for p in (left,right))
                        assert lc!=rc
                        # All represented paths of each named function are legal.
                        val,legal=runtime.execute_all(ns)
                        for c in (lc,rc):
                            assert np.all(legal[labels==c]& (val[labels==c]>=0))
                        assert sorted(z[0,labels==lc])==sorted(z[0,labels==rc])
                        assert val[bank.index(left)]!=val[bank.index(right)]
                        assert decide(ns,z,'nonnegative_final','function')['status']=='abstain'
                    for d in runtime.DOMAINS:
                        for q in runtime.POOLING:
                            before=runtime.decode(ns,z,d,q)
                            regular=decide(ns,z,d,q);eps=3e-5
                            robust=decide(ns,z,d,q,eps=eps)
                            u,v=regular['status']=='research_candidate',robust['status']=='research_candidate'
                            stats.update(comparisons=1,default_accept=u,perturbation_accept=v)
                            if not u:assert not v
                            if u:assert before==(regular['plan'],regular['checked_integer_answer'])
                            if not v:continue
                            assert robust==regular
                            c=labels[bank.index(before[0])]
                            # Direct and random perturbations do not change the
                            # class or answer. Tied representatives may change.
                            noise=np.random.default_rng(279+n+row).uniform(-eps,eps,z.shape)
                            for new in (z+noise,z+np.where(labels==c,-eps,eps)[None,:]):
                                p,y=runtime.decode(ns,new,d,q)
                                assert labels[bank.index(p)]==c and y==before[1]
                                stats['perturbation_checks']+=1
    assert fixture is not None
    for x in (-1,1.1,float('nan'),True,None,'0'):
        try:decide((2,3,4),np.zeros((1,144)),eps=x)
        except ValueError:stats['invalid_epsilon']+=1
        else:raise AssertionError('invalid epsilon accepted')
    return dict(counts=stats,multiset_tie_declined=True)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
