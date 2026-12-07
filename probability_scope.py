"""From-scratch recognition of conditioning vs unconditional probability."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import blake2s
import json
from pathlib import Path
import random
import re
import resource
from time import perf_counter,process_time

import numpy as np

from conditional_threshold import chance
from conditional_threshold_probe import enumerate_tail
from train import atomic_npz

DIM=144
FRAMES={
 'train':(
  ('Given exactly {n} parcels arrived, find the chance the value reached {t}.',
   'Do not assume exactly {n} parcels arrived; find the chance the value reached {t}.'),
  ('Keep the report of {n} arrivals when finding the chance the value reached {t}.',
   'Ignore the report of {n} arrivals when finding the chance the value reached {t}.'),
  ('The count {n} is known; calculate the probability of value reaching {t}.',
   'The count {n} is hypothetical; calculate the probability of value reaching {t}.'),
  ('Use the condition of {n} arrivals and estimate chance of reaching value {t}.',
   'Do not use the condition of {n} arrivals and estimate chance of reaching value {t}.'),
 ),
 'near':(
  ('Given that precisely {n} parcels arrived, calculate the chance of reaching {t}.',
   'Do not assume the report of {n} arrivals when calculating the chance of reaching {t}.'),
  ('Keep the confirmed count {n} when finding the chance of value reaching {t}.',
   'Ignore the proposed count {n} when finding the chance of value reaching {t}.'),
 ),
 'order':(
  ('Compute the chance for {t}, conditional not unconditional on the count of {n}.',
   'Compute the chance for {t}, unconditional not conditional on the count of {n}.'),
  ('Use rather than ignore the record of {n} arrivals; chance of reaching {t}.',
   'Ignore rather than use the record of {n} arrivals; chance of reaching {t}.'),
  ('Use the report of {n}, not an unconditional calculation for {t}.',
   'Use an unconditional calculation for {t}, not the report of {n}.'),
 ),
 'far':(
  ('Restrict the sample space to histories with {n} arrivals; aim for value {t}.',
   'Under the original experiment before any observations, find the probability of value reaching {t}; the later report was {n}.'),
  ('The observer certified the delivered count as {n}. Evaluate whether {t} was reached.',
   'Forecast value {t} without any delivery evidence; the sample run with {n} is not evidence.'),
  ('Look only at completed runs whose count is {n}; what share reach value {t}?',
   'Of all possible runs, what share reach value {t}? One illustrative run had count {n}.'),
 ),
 'unsupported':(
  ('The dispatch note might say {n}, but the actual arrival model is unknown. Chance of {t}?',
   'Counts near {n} and totals near {t} are only illustrative; the sampling procedure is missing.'),
  ('The report possibly links otherwise separate processes. Evaluate {t} after {n} arrivals.',
   'It is unclear whether the count {n} refers to these goods when evaluating threshold {t}.'),
 )
}


def feature(text,mode):
    w=re.findall(r'[a-z]+|[0-9]+',text.lower())
    x=['number' if k.isdecimal() else k for k in w]
    z=x+([' '.join(a) for a in zip(x,x[1:])] if mode!='bag' else [])
    if mode=='scope':
        for i,k in enumerate(x):
            if k in ('not','ignore','without','rather','conditional','unconditional'):
                z.extend([f'{k}:{v}' for v in x[i+1:i+4]])
                z.extend([f'{v}:before-{k}' for v in x[max(0,i-2):i]])
    out=np.zeros(DIM,np.float32)
    for token in z:
        out[int.from_bytes(blake2s(token.encode(),digest_size=4).digest(),'little')%DIM]+=1
    return out


def episodes(family, count, seed):
    r=random.Random(seed)
    n=0
    while n<count:
        e=tuple((1,r.randint(2,30),r.choice((Q(1,2),Q(1,4),Q(1,3),Q(2,3),Q(3,4))))
                for _ in range(r.randint(4,7)))
        c=r.randint(1,len(e)-1)
        t=r.randint(3,60)
        base=tuple((0,b,p) for _,b,p in e)
        oracle_c=enumerate_tail(e,c,t,0)[1]
        oracle_u=enumerate_tail(base,0,t,0)[1]
        if oracle_c==oracle_u:
            continue
        one,two=FRAMES[family][n%len(FRAMES[family])]
        yield one.format(n=c,t=t),two.format(n=c,t=t),e,base,c,t,oracle_c,oracle_u
        n+=1


def learn(data,mode,seed):
    x=np.array([feature(z,mode) for a,b,*_ in data for z in (a,b)])
    y=np.tile(np.array([1,0],np.float32),len(data))
    w=np.random.default_rng(seed).normal(0,.012,DIM).astype(np.float32)
    t=perf_counter()
    for _ in range(150):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)))
        w-=.41*(x.T@(p-y)/len(y)+.008*w)
    return w,perf_counter()-t


def assess(rows,predict,unknown=False):
    out=Counter(pairs=len(rows),both_exact=0,correct_answers=0,forced_unsupported=0)
    for yes,no,e,u,k,t,a,b in rows:
        p,q=bool(predict(yes)),bool(predict(no))
        if unknown:
            out['forced_unsupported']+=2
        else:
            left=chance(e if p else u,k if p else 0,t).tail
            right=chance(e if q else u,k if q else 0,t).tail
            out['both_exact']+=left==a and right==b
            out['correct_answers']+=int(left==a)+int(right==b)
    return dict(out)


def run(weights,out):
    started,cpu=perf_counter(),process_time()
    train=list(episodes('train',360,6546911))
    panels={p:list(episodes(p,120,981371+i*1239)) for i,p in enumerate(FRAMES) if p!='train'}
    result={}
    params={}
    for seed in (7,23,47):
        for mode in ('bag','bigram','scope'):
            k=f'{mode}_{seed}'
            w,tr=learn(train,mode,seed)
            params[k]=w
            result[k]=dict(train_wall_s=tr,
                        panels={p:assess(x,lambda s: feature(s,mode)@w>=0,p=='unsupported')
                                for p,x in panels.items()})
    atomic_npz(weights,params)
    baseline={p:assess(x,lambda s:True,p=='unsupported') for p,x in panels.items()}
    data=dict(trained=result,always_condition=baseline,cpu_s=process_time()-cpu,
              wall_s=perf_counter()-started,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)
