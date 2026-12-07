"""Force role changes under nearly identical wording in scratch training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np

from natlang_atoms import candidates,panel,tokens
from natlang_fact_model import A,TRAIN_NAMES,TEST_NAMES,fixtures,vector
from train import atomic_npz

MARKS={'allegedly','maybe','may','might','could','possibly','claims','claimed','reportedly','seems','thought'}
CLAUSE={';','.','but','yet','whereas'}
NEG={'not','neither','nor',"isn't",'never'}


def contrast(seed,count,train):
    r=random.Random(seed)
    names=TRAIN_NAMES if train else TEST_NAMES
    for i in range(count):
        x,y=r.sample(names,2)
        a,b=r.sample(A,2)
        u,v=x.lower(),y.lower()
        j=i%6
        if train:
            if j==0:
                s=f'{x} is {a} but {y} is not {a}.'
                g={(u,a,True),(v,a,False)}
            elif j==1:
                s=f'{x} might be {a}; {y} is {a}.'
                g={(v,a,True)}
            elif j==2:
                s=f'{x} is {a} only according to a claim; {y} is {b}.'
                g={(v,b,True)}
            elif j==3:
                s=f'{x} is {a} and not {b}; {y} is {b} and not {a}.'
                g={(u,a,True),(u,b,False),(v,b,True),(v,a,False)}
            elif j==4:
                s=f'{x} is reportedly {a}, whereas {y} is actually {a}.'
                g={(v,a,True)}
            else:
                s=f'{x} and {y} are both {a}, but not {b}.'
                g={(u,a,True),(v,a,True),(u,b,False),(v,b,False)}
        else:
            if j==0:
                s=f'{x} is {a}, whereas {y} is not {a}.'
                g={(u,a,True),(v,a,False)}
            elif j==1:
                s=f'{x} could be {a}. In fact, {y} is {a}.'
                g={(v,a,True)}
            elif j==2:
                s=f'{x} is supposedly {a}; {y} is definitely {b}.'
                g={(v,b,True)}
            elif j==3:
                s=f'{x} is not {b} but is {a}; {y} is not {a} but is {b}.'
                g={(u,a,True),(u,b,False),(v,b,True),(v,a,False)}
            elif j==4:
                s=f'{x} is allegedly {a}, but {y} truly is {a}.'
                g={(v,a,True)}
            else:
                s=f'{x} and {y} are both {a}, and neither is {b}.'
                g={(u,a,True),(v,a,True),(u,b,False),(v,b,False)}
        yield s,g


def features(s,pair,structured):
    raw=vector(s,pair,'link')
    out=np.zeros(12,np.float32)
    if not structured:return np.concatenate((raw,out))
    w=[x.lower() for x in tokens(s)]
    who,attr=pair
    names={n for n,a in candidates(s)}
    for i,x in enumerate(w):
        if x!=attr:
            continue
        edge=max((j for j in range(i) if w[j] in CLAUSE),default=-1)
        active=[j for j in range(edge+1,i) if w[j] in names]
        local=w[edge+1:i]
        src=w[active[-1]] if active else None
        q=w[i+1:i+6]
        same=src==who or (len(active)>1 and 'and' in local and not any(x in local for x in ('is','was','are') if x in local[:local.index(w[active[-1]])]))
        out+=np.array([same,src is not None and src!=who,src is None,who in local,
                       any(y in NEG for y in local),any(y in MARKS for y in local),
                       any(y in MARKS for y in q),'claim' in q,'but' in q,'is' in local,
                       'are' in local,'both' in local],np.float32)
    return np.concatenate((raw,out*2))


def matrix(rows,structured):
    examples=[]
    grades=[]
    ids=[]
    for s,truth in rows:
        pairs=candidates(s)
        ids.append(pairs)
        for a,b in pairs:
            examples.append(features(s,(a,b),structured))
            grades.append(1 if (a,b,True) in truth else 2 if (a,b,False) in truth else 0)
    return np.array(examples),np.array(grades),ids


def fit(rows,structured,seed):
    x,y,_=matrix(rows,structured)
    w=np.random.default_rng(seed).normal(0,.012,(x.shape[1],3)).astype(np.float32)
    begin=perf_counter()
    for _ in range(190):
        a=x@w
        z=np.exp(a-a.max(axis=1,keepdims=True))
        z/=z.sum(axis=1,keepdims=True)
        z[np.arange(len(y)),y]-=1
        w-=.4*(x.T@z/len(x)+.005*w)
    return w,perf_counter()-begin


def score(target,data,w):
    x,labels,keys=data
    logits=x@w
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    pred=p.argmax(1)
    scores={}
    for tol in (0,.8,.95):
        r=Counter(correct=0,wrong=0,gold=0,all_atoms=0,negative_hit=0)
        i=0
        for (_,truth),pairs in zip(target,keys):
            got=set()
            for n,k in pairs:
                z=pred[i]
                if z and p[i,z]>=tol:
                    got.add((n,k,z==1))
                i+=1
            r['correct']+=len(got&truth)
            r['wrong']+=len(got-truth)
            r['gold']+=len(truth)
            r['all_atoms']+=got==truth
            r['negative_hit']+=sum(not s for _,_,s in got&truth)
        scores[str(tol)]=dict(r)
    return scores


def run(source,weights,out):
    t,cpu=perf_counter(),process_time()
    train=list(fixtures(27198,720,'train'))
    samples={'ordinary':train+list(fixtures(189711,360,'train')),
             'contrast':train+list(contrast(8157139,360,True))}
    tests={'fresh':list(contrast(182391,240,False)),
           'remote':list(fixtures(816192,240,'far')),'official':list(panel(source))}
    results={}
    wts={}
    for advanced in (False,True):
        mat={k:matrix(r,advanced) for k,r in tests.items()}
        for mode,rows in samples.items():
            for seed in (7,23,47):
                w,z=fit(rows,advanced,seed)
                label=f'{mode}_{int(advanced)}_{seed}'
                wts[label]=w
                results[label]=dict(train_wall_s=z,panels={n:score(r,mat[n],w) for n,r in tests.items()})
    atomic_npz(weights,wts)
    out.write_text(json.dumps(dict(results=results,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.source,a.weights,a.out)
