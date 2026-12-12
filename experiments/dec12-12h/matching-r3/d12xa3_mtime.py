"""One frozen MA3 benchmark from typed tuples to full ordered source vector.
No labels or predictions from prior learning. Timing only; no promotions.
"""
import argparse,json,math,time,statistics,platform
from collections import defaultdict,Counter
from pathlib import Path
from fractions import Fraction
import numpy as np
import d12xa3_mverify as V
import d12xa3_partition as D
G=V.G;X=V.X
assert G.H(Path(V.__file__))=='a90e4879fb23fb8a918df4a811317434456ab994d67825d3f3a4cc9a43d15870'
assert G.H(Path(D.__file__))=='b18f910d769cad1e2e11b1d2ab4384e9ee219ee17c0a80a81a3cefa5455dcc2c'
assert G.H(Path(X.__file__))=='e009756c797dd27c471a0c0747a45071641d9092a7aee5d690b4c7228cc5a3d4'

# Verbatim floating core from independent Hamming checker SHA-256
# 427e69b7d51830141c3f390579316f61c012d5c142fd3571b77460f44fe3a184.
def assign(cost):
 # Rectangular Hungarian potentials, independent from register-use bitmask DP.
 n,m=cost.shape;u=[0.]*(n+1);v=[0.]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
 for i in range(1,n+1):
  p[0]=i;j0=0;low=[float('inf')]*(m+1);used=[False]*(m+1)
  while True:
   used[j0]=True;i0=p[j0];delta=float('inf');j1=0
   for j in range(1,m+1):
    if not used[j]:
     cur=float(cost[i0-1,j-1])-u[i0]-v[j]
     if cur<low[j]:low[j]=cur;way[j]=j0
     if low[j]<delta:delta=low[j];j1=j
   assert math.isfinite(delta)
   for j in range(m+1):
    if used[j]:u[p[j]]+=delta;v[j]-=delta
    else:low[j]-=delta
   j0=j1
   if p[j0]==0:break
  while True:
   j1=way[j0];p[j0]=p[j1];j0=j1
   if j0==0:break
 result=[None]*n
 for j in range(1,m+1):
  if p[j]:result[p[j]-1]=j-1
 assert len(set(result))==n
 return result


def approximate(x,s,z):
    # Same bounded benchmark inputs; never call with logits outside [-2,2].
    o=X.options(x,s,z);n=len(x);r=len(s)-1
    cost=np.full((r,len(z)),1e6)
    g=[]
    for t,opts in enumerate(o):
        row=z[t];j=max(opts,key=row.__getitem__);g.append(j)
        for k in opts:
            if k>=n:cost[k-n,t]=row[j]-row[k]
    for j,t in enumerate(assign(cost)):
        if cost[j,t]>=1e5:raise ValueError('infeasible')
        g[t]=j+n
    return tuple(g)

def array_dp(batch):
    n=len(batch[0][0]);m=len(batch[0][1])
    scores=np.array([case[2] for case in batch])
    ok=np.zeros(scores.shape,dtype=bool)
    for b,(x,s,z) in enumerate(batch):
        for t,opts in enumerate(X.options(x,s,z)):ok[b,t,list(opts)]=True
    return [tuple(g)for g in D.decode(scores,ok,n)[1].tolist()]

def solve(kind,batch):
    if kind=='numpy32':return array_dp(batch)
    if kind=='numpy1':return [array_dp([row])[0] for row in batch]
    solver={'dyadic':X.action,'mask':X.exact_dp,'float':approximate}[kind]
    return [solver(*row)for row in batch]

def compare(batch,guess,reference):
    changed=bad=0
    gap=Fraction()
    for (x,s,z),g,r in zip(batch,guess,reference):
        assert len(g)==len(r)and set(range(len(x),len(x)+len(s)-1))<=set(g)
        assert all(j in p for j,p in zip(g,X.options(x,s,z)))
        if g!=r:
            changed+=1
            d=sum(Fraction(row[a])-Fraction(row[b])for a,b,row in zip(r,g,z))
            assert d>=0 and (d or r<g)
            if d>0:bad+=1
            gap=max(gap,d)
    return dict(different=changed,inferior=bad,max_exact_gap=str(gap))

def run(path):
    assert G.H(path)==V.INPUT
    groups=defaultdict(list)
    for line in path.read_bytes().splitlines():
        (m,style,kind,i),row=G.frame(line)
        assert all(abs(a)<=2 for r in row[2] for a in r)
        groups[m,style,kind].append(row)
    cells=[];tot=defaultdict(Counter)
    for (m,style,kind),batch in groups.items():
        assert len(batch)==32
        arms=['dyadic','float']
        if m<=10:arms.append('mask')
        if m<=6:arms+=['numpy1','numpy32']
        elapsed=defaultdict(list);answers={};cold={}
        for arm in arms:
            D.destinations.cache_clear()
            subset=batch if arm=='numpy32' else batch[:1]
            tic=time.perf_counter_ns()
            solve(arm,subset)
            cold[arm]=time.perf_counter_ns()-tic
        # One timing per method on the whole 32-record cell, rotated starts.
        for trial in range(5):
            k=trial%len(arms)
            for arm in arms[k:]+arms[:k]:
                tic=time.perf_counter_ns()
                out=solve(arm,batch)
                elapsed[arm].append(time.perf_counter_ns()-tic)
                if trial==0:answers[arm]=out
                else:assert out==answers[arm]
        metric={a:compare(batch,out,answers['dyadic'])for a,out in answers.items()}
        if 'mask'in arms:assert not metric['mask']['different']
        for arm,v in metric.items():
            tot[arm]['rows']+=len(batch);tot[arm]['different']+=v['different'];tot[arm]['inferior']+=v['inferior']
        cells.append(dict(m=m,layout=style,kind=kind,ns_first=cold,ns_trials=elapsed,
          median_ns32={a:statistics.median(v)for a,v in elapsed.items()},agreement=metric))
    assert len(cells)==36
    x=(1,1,1);s=((1,2,1,1),)*2
    z=((0.,2.**-54,0.,0.),(1.,)*4,(0.,)*4,(0.,)*4)
    exact=X.action(x,s,z);f=array_dp([(x,s,z)])[0]
    assert exact[0]==1 and f[0]==0
    return dict(cells=cells,parity=tot,roundoff_witness=dict(exact=exact,fp=f))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--input',type=Path);a=p.parse_args()
    d=run(a.input or a.out.with_name('d12xa3-mdata.jsonl'))
    a.out.write_text(json.dumps(dict(route='one MA3 typed additive action latency; not application timing',source_sha=G.H(Path(__file__)),input_sha=V.INPUT,numpy=np.__version__,python=platform.python_version(),**d),sort_keys=True,separators=(',',':')))
