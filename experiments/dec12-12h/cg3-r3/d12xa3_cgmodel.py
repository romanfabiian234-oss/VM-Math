"""CG3: masked feature reader and six matched training losses.
Data provenance via d12xa3_cgdata.py and its SHA-verified JSONL.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import argparse,json,math
import numpy as np
import d12xa3_partition as D
import d12xa3_cgdata as G
H=lambda p:sha256(p.read_bytes()).hexdigest()
assert H(Path(D.__file__))=='b18f910d769cad1e2e11b1d2ab4384e9ee219ee17c0a80a81a3cefa5455dcc2c'
assert H(Path(G.__file__))=='ad1e32736a9d610a901414a08256d7b35ba7c5dcd28a1054887952afa23e8f11'
HASH={'train':'2c2c6989825911d400ef78cd4147a837a03e7c77c750be03784e27f6c512455b',
      'held':'32f45638fe3a2b080f0928210331c6dc2707dad0d13da1a6c86ba16f6bdc8787'}
L2=1e-4

class Frame:
    """No sample identity/ground truth in model features. Viability and prior offsets from raw masks only."""
    def __init__(self,n,m,batch):
        self.n=n;self.m=m
        b=len(batch);e=2*m;s=n+m-1
        self.ok=np.zeros((b,e,s),dtype=bool)
        self.X=np.zeros((b,e,s,5))
        self.style=np.array([r[0] for r in batch])
        for i,(_,x,steps,cues) in enumerate(batch):
            for t,opts in enumerate(G.candidates(x,steps,cues)):
                for j,f in opts:
                    self.ok[i,t,j]=True;self.X[i,t,j]=f
        self.flat=self.X.reshape(-1,5)
    def logits(self,w):
        return (self.flat@w).reshape(self.ok.shape)

def load(path,split):
    assert H(path)==HASH[split]
    buckets=defaultdict(list)
    for row in path.read_text(encoding='ascii').splitlines():
        seed,n,m,style,i,x,s,cues,y=json.loads(row)
        buckets[seed,n,m].append(((style,x,s,cues),[g for mass,rank,g in y]))
    out=defaultdict(list)
    for (seed,n,m),rows in buckets.items():
        frames,gold=zip(*rows)
        out[seed].append((Frame(n,m,frames),np.array(gold)))
    assert len(out)==3
    return out

class Loss:
    def __init__(self,fr,g,arm):
        assert arm in G.ARMS
        self.frame=fr
        self.g=g;self.arm=arm
        self.mode='connected' if arm=='joint' else ('count' if arm=='count' else 'local')
        self.one=np.eye(fr.ok.shape[2])[g]
        assert np.all(self.one<=fr.ok)
        self.mask=fr.ok
        self.offset=0.
        if arm in ('viable','offset'):
            p=D.infer(np.zeros(fr.ok.shape),fr.ok,fr.n)[1]
            self.mask=p>0
            if arm=='offset':
                self.offset=np.log(np.where(self.mask,p,1.))
        if arm=='conditional':
            reps=self.one.sum(axis=1)
            must=(np.take_along_axis(reps,g,axis=1)==1)&(g>=fr.n)
            self.mask=np.where(must[:,:,None],self.one>0,fr.ok)
        assert np.all(self.one<=self.mask)
    def eval(self,w):
        fr=self.frame
        z=fr.logits(w)+self.offset
        logZ,p=D.infer(z,self.mask,fr.n,self.mode)
        value=(logZ.sum()-(self.one*z).sum())/self.g.size
        grad=((p-self.one).reshape(-1)@fr.flat)/self.g.size
        return value,grad

def objective(parts,w):
    v,g=zip(*(p.eval(w) for p in parts))
    # Every shape bucket has the same row count. Normalize by its own edge total.
    return sum(v)/len(v)+L2*(w@w)/2,sum(g)/len(g)+L2*w

def bfgs(parts):
    w=np.zeros(5);I=np.eye(len(w));B=3.*I
    v,g=objective(parts,w);trace=[]
    for _ in range(40):
        d=-B@g
        d/=max(1.,float(np.linalg.norm(d)))
        u=w+d
        t,h=objective(parts,u)
        y=h-g;delta=y@d
        if delta>1e-20:
            F=I-np.outer(d,y)/delta
            B=F@B@F.T+np.outer(d,d)/delta
        w,v,g=u,t,h
        trace.append((v,np.max(np.abs(g)),w.tolist()))
    return w,trace

def validate(groups):
    # Probe one fixed TRAIN point, no optimization or held-set reads.
    w=np.array([.25,-.375,.125,.25,.0625])
    drift=0.;trials=0;check=0
    from itertools import product
    for teacher in range(2):
        for arm in G.ARMS:
            parts=[Loss(f,g[:,teacher],arm)for f,g in groups]
            v,g=objective(parts,w)
            for delta in np.eye(5)*1e-5:
                diff=objective(parts,w+delta)[0]-objective(parts,w-delta)[0]
                drift=max(drift,abs(diff/2e-5-g[delta.argmax()]))
                trials+=1
            for p in parts:
                # For first flat and mixed rows verify support and exact log likelihood by direct enumeration.
                f=p.frame
                for i in [0,len(p.g)//2]:
                    available=[np.flatnonzero(row)for row in f.ok[i]]
                    raw=np.array(list(product(*available)))
                    required=set(range(f.n,f.n+f.m-1))
                    valid=np.array([required<=set(q)for q in raw])
                    legal=raw[valid]
                    channels=np.eye(f.ok.shape[-1])[legal]
                    marginal=channels.mean(0)
                    if arm=='joint':subset=legal
                    elif arm=='count':subset=raw[((raw>=f.n).sum(1)>=f.m-1)]
                    else:
                        allowed=f.ok[i].copy()
                        if arm in ('offset','viable'):allowed=marginal>0
                        elif arm=='conditional':
                            for t in range(len(available)):
                                allowed[t]=False
                                for j in available[t]:
                                    row=p.g[i].copy();row[t]=j
                                    allowed[t,j]=required<=set(row)
                        assert np.array_equal(allowed,p.mask[i])
                        subset=raw[np.all(allowed[np.arange(len(available)),raw],axis=1)]
                    z=f.logits(w)[i]
                    if arm=='offset':
                        assert np.allclose(np.exp(p.offset[i])[p.mask[i]],marginal[p.mask[i]])
                        z+=p.offset[i]
                    a=z[np.arange(len(available)),subset].sum(1)
                    ln,mu=D.infer(z[None],p.mask[i:i+1],f.n,p.mode)
                    prob=np.exp(a);probs=prob/prob.sum()
                    brute=np.zeros_like(z);np.add.at(brute,(np.arange(len(available)),subset),probs[:,None])
                    assert abs(ln[0]-np.log(prob.sum()))<1e-12 and abs(mu[0]-brute).max()<1e-12
                    check+=1
    assert drift<1e-8
    return dict(loss_directional_checks=trials,gradient_error=float(drift),direct_support_checks=check)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--train',type=Path)
    a=p.parse_args()
    groups=load(a.train or a.out.with_name('d12xa3-cgdata.train.jsonl'),'train')
    a.out.write_text(json.dumps(dict(route='CG3 TRAIN-only loss validation, no optimization or held read',source_sha=H(Path(__file__)),**validate(groups[G.SEEDS[0]])),sort_keys=True))
