"""Scratch proof-row ranking: a learned proposal never certifies the goal itself."""
from dataclasses import dataclass
from fractions import Fraction as Q
from random import Random
import numpy as np
from linear_goal import solve,verify


@dataclass(frozen=True)
class Case:
    n:int
    rows:tuple
    goal:dict
    planted:tuple


def build(seed,kind,d,noise):
    r=Random(seed)
    n=14+noise+d
    ids=list(range(n))
    r.shuffle(ids)
    core=ids[:d+2]
    next_id=iter(ids[d+2:]).__next__
    ans={x:Q(r.randrange(-25,26),r.randrange(1,6)) for x in range(n)}
    goal={core[0]:1}
    stage=[]
    if kind in ("line","affine","twisted"):
        for j in range(d):
            v=1 if kind=="line" else r.choice((-3,-2,1,2))
            stage.append({core[j]:1,core[j+1]:v})
        stage.append({core[d]:1})
    elif kind=="window":
        head,tail=core[:2]
        goal={head:1,tail:-1}
        inter=core[2:]
        stage=[{head:1,inter[0]:-1}]+[{inter[i]:1,inter[i+1]:-1} for i in range(len(inter)-1)]
        stage.append({inter[-1]:1,tail:-1})
    else:
        raise ValueError("generator")
    if seed%7==0:
        stage.pop()
    pool=[(True,raw) for raw in stage]
    for j in range(noise):
        free=next_id()
        if kind=="twisted":
            a,b=r.sample(core,2)
            v={a:r.choice((-2,-1,1,2)),b:r.choice((-1,1)),free:1}
        elif j%3==0:
            v={free:2}
        else:
            v={r.choice(core):r.choice((-2,1,2)),free:1}
        pool.append((False,v))
    out=[]
    for label,row in pool:
        u=r.choice((-3,-2,1,2,3))
        vec={i:u*x for i,x in row.items()}
        rhs=sum(a*ans[i] for i,a in vec.items())
        out.append((label,vec,rhs))
    if seed%11==0:
        flag,row,b=out[-1]
        out.append((False,row,b+Q(1,3)))
    r.shuffle(out)
    return Case(n,tuple((a,b) for f,a,b in out),goal,tuple(i for i,z in enumerate(out) if z[0]))


def matrix(case):
    a=np.array([[r.get(i,0) for i in range(case.n)] for r,b in case.rows],dtype=np.float64)
    g=np.array([case.goal.get(i,0) for i in range(case.n)])
    return a,g


def features(case,depth,invariant=False):
    a,g=matrix(case)
    b=np.abs(a)>0
    degree=b.sum(0)
    mag=np.abs(a).sum(1,keepdims=True)
    denom=np.where(mag>0,mag,1) if invariant else np.maximum(mag,1)
    c=np.abs(a)/denom
    plus=np.sum(a>0,1)
    polarity=np.minimum(plus,b.sum(1)-plus) if invariant else plus
    row=[np.ones(len(b)),b.sum(1),b@np.abs(g),(b@degree)/np.maximum(b.sum(1),1),
         polarity,c@np.abs(g)]
    # Alternating messages keep column/row indices exchangeable.
    cur=np.abs(g).astype(float)
    origins=(degree==1).astype(float)
    for _ in range(depth):
        goal=c@cur
        uniqueness=c@origins
        row.extend((goal,uniqueness))
        cur=np.maximum(cur,(b.T@goal)/np.maximum(degree,1))
        origins=np.maximum(origins,(b.T@uniqueness)/np.maximum(degree,1))
    return np.stack(row,1)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))


def learn(cases,seed,depth,h=12,*,invariant=False):
    arrays=[]
    labs=[]
    for c in cases:
        full=solve(c.n,c.rows,c.goal)
        if full.status!="proved":
            continue
        gold={i for i,w in full.weights if w}
        arrays.append(features(c,depth,invariant))
        labs.extend(int(i in gold) for i in range(len(c.rows)))
    x=np.concatenate(arrays)
    y=np.array(labs)
    w=np.random.default_rng(seed)
    mat=w.normal(0,.07,(x.shape[1],h))
    up=w.normal(0,.05,h)
    # Balance support vs distractor labels without sacrificing natural test frequency.
    density=y.mean()
    importance=np.where(y, .5/density,.5/(1-density))
    for _ in range(200):
        hidden=np.tanh(x@mat)
        err=importance*(sigmoid(hidden@up)-y)/len(y)
        mat-=.28*(x.T@((1-hidden*hidden)*err[:,None]*up[None,:])+.003*mat)
        up-=.28*(hidden.T@err+.003*up)
    return {"depth":depth,"invariant":invariant,"mat":mat.tolist(),"up":up.tolist()}


def score(case,model):
    return np.tanh(features(case,model["depth"],model.get("invariant",False))@np.array(model["mat"]))@np.array(model["up"])


def choose(scores,k):
    return tuple(sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:k])


def local_proof(case,rows,*,check_global=True):
    chosen=tuple(case.rows[i] for i in rows)
    out=solve(case.n,chosen,case.goal)
    if out.status!="proved":
        return "abstain",None
    if not verify(case.n,chosen,case.goal,out):
        return "rejected",None
    if check_global:
        consistent=solve(case.n,case.rows,{})
        if consistent.status!="proved" or not verify(case.n,case.rows,{},consistent):
            return "global_conflict",None
    return "proved",out.answer
