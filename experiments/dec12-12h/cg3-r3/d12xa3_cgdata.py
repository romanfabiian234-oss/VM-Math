"""Protocol CG3 v1. Deterministic integer-only data generation, no natural records or corpus.
Physical inputs and register values constrain possible sources before sampling a connection.
All complete connected assignments are eligible; the generator never exposes a hidden anchor DAG.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
from functools import lru_cache
import argparse,json,random,platform

SEEDS=(107,509,1601)
BETAS=(-2,-1,2,1,1)
RULES=((1,0,1,2),(2,1,1,1),(1,2,1,1),(2,2,1,2),(1,2,2,2))
TEACHERS=('main','interaction')
ARMS=('joint','local','viable','offset','count','conditional')
LOCK=dict(objective='average negative log likelihood divided by operand count per row plus 0.0001 * squared parameter norm / 2',
  arms=ARMS,teachers=TEACHERS,features='register, immediate predecessor, ternary cue A, ternary cue B, binary cue C',
  teacher='log2 potential -2 R - 1 latest + 2 A + B + C; interaction also + 2 R A',
  cues='Independent uniform 0..17 per available positional source BEFORE scoring; no true role or numeric feature. One nuisance channel is not a grammar.',
  masks='raw equal-value candidate mask; no eligible source earlier than x or at/after step; connected requires ALL nonfinal registers used. Count surrogate at least m-1 register picks. Viable removes cells absent from every valid graph. Offset uses per-edge uniform connected marginal as multiplicative training prior. Conditional masks all but actual choice whenever removing it would orphan a register. Joint/conditional losses sum over complete graphs or per-edge conditionals respectively. Every arm evaluated with same raw connected decoder; no held graph or prior at inference.',
  splits='TRAIN: n=3,4 x steps=2,3 x two styles x 256 rows. Held: n=5,6 x steps=4,5,6 x two styles x 128 rows. Per seed, no replacement for degenerate cases, raw cue repeats kept. New widths/depths but same controlled grammar.',
  optimizer='CPU float64 single thread, 40 full-batch BFGS steps, initial zero w and inverse 3I. Cap step norm 1. Arm invalid if final maxabs gradient exceeds 1e-5. No sweep. Connected decoder uses ascending-ID tie handling.',
  metrics='Within-row nats / operand: KL(teacher||fit); expected role = mean teacher probability at first predicted marginal-max source. Observed role and exact-MAP graph separately; report teacher-relative mass of MAP graph. Average per-row metrics with equal weights, no selection by subpanel.',
  gate='All three seeds vs strongest non-joint arm per metric: main KL smaller by >=0.01 nat/operand AND main expected role higher by >=0.01; interaction expected role not worse by >0.01. All fits must converge. Failure rejects comparative advantage; no resampling or retuning. No claim of prose.',
  provenance='Generator CPython 3.12.16 standard library. Exact seeded random.Random integer rejection. One integer rank per teacher and row; all observations and cue draws occur first. No model truth at evaluation beyond labels/metrics. Known oracle is not an adaptive fit.')

def context(seed,n,m,style,index):
    assert style in ('flat','mixed')
    rng=random.Random('CG3-X/%d/%d/%d/%s/%d'%(seed,n,m,style,index))
    if style=='flat':
        x=[1]*n;s=[RULES[2]]*m
    else:
        x=[1,2]+[1+rng.randrange(2)for _ in range(n-2)];rng.shuffle(x)
        s=[]
        for _ in range(m):
            eligible=[q for q in RULES if not s or s[-1][-1] in q[::2]]
            s.append(rng.choice(eligible))
    # Draw cues for every temporal source, including equal-value ineligible decoys.
    cues=[''.join(chr(65+rng.randrange(18))for _ in range(n+t//2))for t in range(2*m)]
    return x,s,cues

def feat(n,t,j,c):
    r=int(j>=n);h=ord(c)-65
    assert 0<=h<18
    return r,int(r and j==n+t//2-1),h//6-1,(h//2)%3-1,h%2

def candidates(x,s,cues):
    n=len(x);v=x+[q[-1]for q in s[:-1]]
    return tuple(tuple((j,feat(n,t,j,c))for j,c in enumerate(row)if v[j]==s[t//2][2*(t%2)]) for t,row in enumerate(cues))

def weights(features,kind):
    r,z,a,b,c=features
    return 1<<(8+sum(u*v for u,v in zip(BETAS,features))+(2*r*a if kind=='interaction' else 0))

def draw(n,m,options,teacher,seed):
    def bit(j):return 0 if j<n else 1<<(j-n)
    opts=tuple(tuple((j,bit(j),weights(f,teacher))for j,f in row)for row in options)
    @lru_cache(None)
    def total(t,d):
        if t==2*m:return int(d==(1<<(m-1))-1)
        return sum(w*total(t+1,d|b)for j,b,w in opts[t])
    mass=total(0,0);assert mass>0
    rank=random.Random(seed).randrange(mass)
    u=rank;d=0;g=[]
    for t,row in enumerate(opts):
        for j,b,w in row:
            block=w*total(t+1,d|b)
            if u<block:
                u//=w;g.append(j);d|=b;break
            u-=block
        else:raise AssertionError('unrank')
    assert u==0 and set(range(n,n+m-1))<=set(g)
    total.cache_clear()
    return [mass,rank,g]

def records(split):
    if split=='train':ns,ms,c=(3,4),(2,3),256
    elif split=='held':ns,ms,c=(5,6),(4,5,6),128
    else:raise ValueError('split')
    for seed,n,m,style,i in product(SEEDS,ns,ms,('flat','mixed'),range(c)):
        x,s,cues=context(seed,n,m,style,i);opt=candidates(x,s,cues)
        samples=[draw(n,m,opt,t,'CG3-Y/%d/%d/%d/%s/%d/%s'%(seed,n,m,style,i,t)) for t in TEACHERS]
        yield json.dumps([seed,n,m,style,i,x,s,cues,samples],separators=(',',':')).encode('ascii')+b'\n'

def export(out):
    recipe=dict(route='CG3 frozen protocol, no training or metric reads',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),protocol=LOCK,seed=SEEDS,files={})
    for split in ('train','held'):
        path=out.with_suffix('.'+split+'.jsonl')
        with path.open('xb')as f:
            for row in records(split):f.write(row)
        count=0
        with path.open('rb')as f:
            for row in records(split):
                assert f.readline()==row;count+=1
            assert not f.read(1)
        assert count==len(SEEDS)*(2048 if split=='train' else 1536)
        recipe['files'][split]=dict(rows=count,bytes=path.stat().st_size,sha256=sha256(path.read_bytes()).hexdigest(),same_bytes=True)
    out.write_text(json.dumps(recipe,sort_keys=True,indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);a=p.parse_args()
    export(a.out)
