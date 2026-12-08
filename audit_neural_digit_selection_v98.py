"""Frozen hard digit comparator inside a novel multi-number selection task."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

from experiment_queue import atomic
from neural_digit_selection_v98 import pick


def uniform_digit_string(rng,width):
    return ''.join(str(rng.randrange(10)) for _ in range(width))


def cases(width,count,seed):
    """Independent synthetic labels; exact ordering is only an offline oracle."""
    rng=Random(seed*100000+width*100+count)
    for i in range(400):
        members=[uniform_digit_string(rng,width) for _ in range(count)]
        tag=('random','long_prefix','max_ties','min_ties')[i%4]
        if tag=='long_prefix':
            prefix=uniform_digit_string(rng,width-1)
            members=[prefix+str(rng.randrange(10)) for _ in range(count)]
        if tag=='max_ties':
            members[0]=members[-1]='9'*width
        if tag=='min_ties':
            members[0]=members[-1]='0'*width
        ints=list(map(int,members));mx=max(ints);mn=min(ints)
        mx_i=ints.index(mx);mn_i=ints.index(mn)
        if (members[mx_i],members[mn_i])!=(max(members),min(members)):
            raise ValueError('disagreeing offline labels')
        yield dict(members=members,maximum=mx_i,minimum=mn_i,tag=tag)


def run(a):
    import torch
    from train_neural_digit_relation_v97 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start,wall=process_time(),perf_counter()
    s=json.loads(a.proof.read_bytes())
    digest=sha256(a.weights.read_bytes()).hexdigest()
    if s.get('arm')!=a.arm or s.get('seed')!=a.seed or s.get('weights_sha256')!=digest:
        raise ValueError('finite proof not bound to current model')
    if not s['certificate']['finite_table_exact']:
        z={'results':{'tested':False,'reason':'finite hard cell not exact'},'cpu_seconds':process_time()-start,'weights_sha256':digest}
    else:
        m,cfg=load_model(a.weights)
        if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError('wrong frozen selector model')
        stats=defaultdict(Counter);digests={}
        with torch.inference_mode():
            for width in (4,8,12):
                for k in (2,3,5,8):
                    rows=list(cases(width,k,98));name=f'width{width}_count{k}';blob=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
                    digests[name]=sha256(blob).hexdigest()
                    digits=torch.tensor([[[int(c) for c in n] for n in r['members']] for r in rows],dtype=torch.long)
                    high=pick(m,digits,'max').tolist();low=pick(m,digits,'min').tolist()
                    for r,x,y in zip(rows,high,low,strict=True):
                        for segment in ('all',name,r['tag']):
                            stats[segment].update(dict(rows=1,max_correct=int(x==r['maximum']),min_correct=int(y==r['minimum']),
                                both_correct=int(x==r['maximum'] and y==r['minimum'])))
        z=dict(results=stats,weights_sha256=digest,inputs=digests,proof_sha256=sha256(a.proof.read_bytes()).hexdigest(),
          cpu_seconds=process_time()-start,wall_seconds=perf_counter()-wall,
          scope='Only supplied max/min preference, frozen neural relation cell, equal-width unsigned decimal values. No symbolic numerical comparisons inside selection; no text or nearest-target tasks.')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True);atomic(a.out,z)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','proof','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('active','control'),required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);run(p.parse_args())
