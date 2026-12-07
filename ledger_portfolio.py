"""Benchmark deterministic and learned search-order selection without changing proofs."""
import argparse
from collections import Counter
import json
from math import log1p
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

import numpy as np

from ledger_joint import joint
from ledger_split import split_exact
from ledger_lattice import possible_lattice
from train import atomic_npz

FAMILIES={
 'train':('binary','repeated','middle','spread'),
 'test':('powers_other_axis','dense_new','paired_crowd','crossed_values','uninformative_total','long_dense')
}


def scenario(r,mode):
    n=r.randint(15,22) if mode!='long_dense' else r.randint(28,45)
    if mode=='binary':
        entries=[(1<<i,r.randrange(0,1000)) for i in range(n)]
    elif mode=='powers_other_axis':
        entries=[(r.randrange(-800,1300),3<<i) for i in range(n)]
    elif mode in ('repeated','dense_new','long_dense'):
        m={'repeated':2,'dense_new':4,'long_dense':3}[mode]
        picks=[(r.randint(1,25),r.randint(1,35)) for _ in range(m)]
        entries=r.choices(picks,k=n)
    elif mode in ('middle','paired_crowd'):
        base=10_000 if mode=='middle' else 80_000
        entries=[(base+r.randrange(base//5),base+r.randrange(base//4)) for _ in range(n)]
    elif mode=='uninformative_total':
        entries=[(1,r.randint(250_000,350_000)) for _ in range(n)]
    else:
        entries=[(r.randrange(-16000,22000),r.randrange(-32000,15000)) for _ in range(n)]
    rows=tuple((a,b,r.randrange(-40,80)) for a,b in entries)
    chosen=r.sample(rows,n//2 if mode!='spread' else r.randint(2,n-2))
    obs=tuple(sum(w[k] for w in chosen) for k in (0,1))
    return rows,obs


def features(w,q):
    n=len(w)
    feats=[n/24.,len({(a,b) for a,b,_ in w})/n]
    for k in range(2):
        vals=[row[k] for row in w]
        magnitude=sum(map(abs,vals))
        low,high=sum(min(x,0) for x in vals),sum(max(x,0) for x in vals)
        center=(q[k]-low)/(high-low+1)
        feats.extend([len(set(vals))/n,max(map(abs,vals))/(magnitude+1),
                      min(center,1-center),log1p(high-low)/20.])
    return np.array([*feats,1],np.float32)


def heuristic(w,q):
    sizes=len(w)
    if sizes>24 or len({(a,b) for a,b,_ in w})*2<=sizes:
        return 'grouped'
    for k in (0,1):
        vals=sorted(abs(r[k]) for r in w)
        if vals[-1]>.20*sum(vals):
            return 'grouped'
    return 'split' if sizes>=16 else 'grouped'


def call(fn,w,q,repeat=1):
    samples=[]
    for _ in range(repeat):
        start=perf_counter()
        result=fn(w,q)
        samples.append(perf_counter()-start)
    return result,median(samples)


def measure(w,q,repeat):
    start=perf_counter()
    accepted=possible_lattice(((a,b) for a,b,_ in w),q)
    screen_t=perf_counter()-start
    if not accepted:
        raise AssertionError("stress generated feasible observations")
    a,at=call(joint,w,q,repeat)
    b,bt=call(split_exact,w,q,repeat)
    done_a=a.status!='unresolved'
    done_b=b.status!='unresolved'
    if done_a and done_b and (a.status,a.values)!=(b.status,b.values):
        raise AssertionError("solvers disagree")
    return w,q,{'grouped':(a,at),'split':(b,bt)},screen_t


def train(data,seed):
    x=np.array([features(w,q) for w,q,_,_ in data])
    y=np.array([a['split'][0].status!='unresolved' and
                (a['grouped'][0].status=='unresolved' or a['split'][1]<a['grouped'][1])
                for _,_,a,_ in data],np.float32)
    weights=np.random.default_rng(seed).normal(0,.02,len(x[0])).astype(np.float32)
    start=perf_counter()
    for _ in range(500):
        p=1/(1+np.exp(-np.clip(x@weights,-30,30)))
        weights-=.8*(x.T@(p-y)/len(y)+.004*weights)
    return weights,perf_counter()-start


def run(out,weights):
    start,cpu=perf_counter(),process_time()
    r=random.Random(918432119)
    training=[measure(*scenario(r,m),2) for m in FAMILIES['train'] for _ in range(18)]
    training_times={}
    maps={}
    for k in (7,23,47):
        maps[f'seed_{k}'],training_times[f'seed_{k}']=train(training,k)
    atomic_npz(weights,maps)
    stats={}
    for mode in FAMILIES['test']:
        records={k:Counter(solved=0,seconds=0.,second_solves=0)
                 for k in ('only_grouped','only_split','grouped_first','split_first','heuristic',
                           'learned_7','learned_23','learned_47','oracle')}
        data=[measure(*scenario(r,mode),3) for _ in range(18)]
        for w,q,metrics,st in data:
            base={k:v for k,v in metrics.items() if v[0].status!='unresolved'}
            best=min(base,key=lambda s:base[s][1]) if base else 'grouped'
            modes={'only_grouped':'grouped','only_split':'split','grouped_first':'grouped',
                   'split_first':'split','heuristic':heuristic(w,q),'oracle':best}
            x=features(w,q)
            modes.update({f'learned_{i}':'split' if x@maps[f'seed_{i}']>=0 else 'grouped'
                          for i in (7,23,47)})
            for key,first in modes.items():
                other='split' if first=='grouped' else 'grouped'
                z,tm=metrics[first]
                records[key]['seconds']+=st+tm
                if z.status=='unresolved' and key not in ('only_grouped','only_split'):
                    zz,extra=metrics[other]
                    records[key]['seconds']+=extra
                    records[key]['second_solves']+=zz.status!='unresolved'
                    z=zz
                records[key]['solved']+=z.status!='unresolved'
        stats[mode]={k:dict(v) for k,v in records.items()}
    report=dict(tests=stats,max_cases_per_family=18,train_wall_s=training_times,
                cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
