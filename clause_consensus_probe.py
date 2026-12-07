"""Independent full-world reference for consensus with uncertain roles."""
import argparse
from collections import Counter
from itertools import permutations,product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from clause_consensus import consensus

T=(frozenset(('observed',)),frozenset(('ask',)),frozenset(('observed','excluded')),
   frozenset(('observed','excluded')))
TARGET_UNKNOWN=(frozenset(('observed',)),frozenset(('ask','excluded')),frozenset(('observed',)),
                frozenset(('ask','excluded')))


def enumerate_forward(rows,obs,allowed,truthful):
    cases={}
    for index in range(len(allowed)):
        for b,c in permutations([i for i in range(len(allowed)) if i!=index],2):
            if b>c:
                continue
            labels=['excluded']*len(allowed)
            labels[index]='ask'
            labels[b]=labels[c]='observed'
            if any(label not in opts for label,opts in zip(labels,allowed)):
                continue
            vals=set()
            for bits in product((0,1),repeat=len(rows)):
                v=[sum(row[j] for k,row in zip(bits,rows) if k) for j in range(4)]
                if (v[b],v[c])==(obs[b],obs[c]):
                    vals.add(v[index])
            if vals or not truthful:
                cases[(index,b,c)]=vals
    if len(cases)==0 or not all(len(x)==1 for x in cases.values()):
        return None
    answers={(j,next(iter(v))) for (j,_,_),v in cases.items()}
    return answers.pop() if len(answers)==1 else None


def panel(seed,kind,count):
    r=random.Random(seed)
    for _ in range(count):
        n=r.randint(4,8)
        if kind in ('redundant','distractor_invalid'):
            w=tuple((1,k+4,2*k+1,2*k+1) for k in (r.randint(1,10) for _ in range(n)))
        elif kind=='question':
            w=tuple((1,k+4,2*k+1,k+4) for k in (r.randint(1,10) for _ in range(n)))
        else:
            w=tuple((1,r.randint(-6,7),r.randint(-9,10),r.randint(-10,12)) for _ in range(n))
        draw=r.sample(w,r.randint(1,n-1))
        obs=tuple(map(sum,zip(*draw)))
        if kind=='distractor_invalid':
            obs=(*obs[:3],obs[3]+1)
        yield w,obs,TARGET_UNKNOWN if kind=='question' else T


def run():
    begin,cpu=perf_counter(),process_time()
    out={}
    for i,name in enumerate(('redundant','distractor_invalid','random','question')):
        counts=Counter(cases=0,correct_mode=0,correct_truthful=0,unconditional_proofs=0,
                       truthful_proofs=0)
        for rows,obs,allowed in panel(751109+i*563,name,192):
            counts['cases']+=1
            for truthful,k,proof in ((False,'correct_mode','unconditional_proofs'),(True,'correct_truthful','truthful_proofs')):
                ref=enumerate_forward(rows,obs,allowed,truthful)
                got=consensus(rows,obs,allowed,truthful=truthful)
                a=(got.target,got.value) if got.status=='proved' else None
                counts[k]+=a==ref
                counts[proof]+=a is not None
        out[name]=dict(counts)
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-begin,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['correct_mode']==x['correct_truthful'] for x in data['panels'].values())
