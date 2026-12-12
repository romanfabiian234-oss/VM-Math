"""Exact nonconvex degree-set diagnostic motivated by a human 'not only one' clause."""
import argparse,time,resource
from itertools import product
from random import Random
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
from cmp61s_crossing_dp import solve as interval
from cmp61s_laminar import score

def solve(B,RS,CS,G,W):
 nr,nc=len(RS),len(CS);patterns=[]
 for j,allowed in enumerate(CS):
  P=[p for p in product((0,1),repeat=nr) if sum(p) in allowed and all(B[i][j]==2 or B[i][j]==p[i] for i in range(nr))]
  if not P:return None
  patterns.append(P)
 lo=[[0]*nr for _ in range(nc+1)];hi=[[0]*nr for _ in range(nc+1)]
 for j in range(nc-1,-1,-1):
  for i in range(nr):lo[j][i]=lo[j+1][i]+min(p[i] for p in patterns[j]);hi[j][i]=hi[j+1][i]+max(p[i] for p in patterns[j])
 states={(0,)*nr:(0,0)}
 for j,P in enumerate(patterns):
  nxt={}
  for counts,(cost,path) in states.items():
   for bits in P:
    new=tuple(x+y for x,y in zip(counts,bits))
    if any(not any(v+lo[j+1][i]<=r<=v+hi[j+1][i] for r in RS[i]) for i,v in enumerate(new)):continue
    extra=sum(w for g,w in zip(G,W) if all(bits[i] for i in g));cand=cost+extra
    if new not in nxt or cand<nxt[new][0]:nxt[new]=(cand,path|sum(x<<(j*nr+i) for i,x in enumerate(bits)))
  states=nxt
  if not states:return None
 value,path=min(states.values());M=[[path>>(j*nr+i)&1 for j in range(nc)] for i in range(nr)]
 assert all(sum(r) in allowed for r,allowed in zip(M,RS)) and all(sum(c) in allowed for c,allowed in zip(zip(*M),CS))
 assert score(M,G,W)==value
 return value,M

def brute(B,RS,CS,G,W):
 nr,nc=len(RS),len(CS);out=[]
 for bits in product((0,1),repeat=nr*nc):
  if not all(b==2 or b==x for row,off in zip(B,range(0,nr*nc,nc)) for b,x in zip(row,bits[off:off+nc])):continue
  M=[bits[i*nc:(i+1)*nc] for i in range(nr)]
  if all(sum(r) in a for r,a in zip(M,RS)) and all(sum(c) in a for c,a in zip(zip(*M),CS)):out.append(score(M,G,W))
 return min(out,default=None)

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rng=Random(6127);C=Counter();start=time.time();cpu=time.process_time();examples=[]
 for k in range(6000):
  nr=rng.randint(1,3);nc=rng.randint(1,3);B=[rng.choices([0,1,2],weights=[1,1,6],k=nc) for _ in range(nr)]
  def allowed(limit,n):return [set(rng.sample(range(limit+1),rng.randint(1,limit+1))) for _ in range(n)]
  R=allowed(nc,nr);D=allowed(nr,nc);G=[rng.sample(range(nr),rng.randint(1,nr)) for _ in range(rng.randint(1,4))];W=[rng.randint(0,5) for g in G]
  z=solve(B,R,D,G,W);m=None if z is None else z[0];truth=brute(B,R,D,G,W);assert m==truth
  hull=interval(B,[(min(s),max(s)) for s in R],[(min(s),max(s)) for s in D],G,W);hm=None if hull is None else hull[0]
  C['exact_world_checks']+=1;C['convex_hull_result_mismatch']+=hm!=m
  if hm!=m and len(examples)<3:examples.append(dict(B=B,R=[sorted(s) for s in R],C=[sorted(s) for s in D],G=G,W=W,exact=m,hull=hm))
  if hm is not None and m is None:C['hull_false_feasibility']+=1
  if hm is not None and m is not None:assert hm<=m;C['hull_understates_feasible_minimum']+=hm<m
 # 'Not exactly one' permits zero without an independent existence axiom.
 z=solve([[2,2]],[{0,2}],[{0,1},{0,1}],[[0]],[1]);assert z[0]==0
 y=interval([[2,2]],[(2,2)],[(0,1),(0,1)],[[0]],[1]);assert y[0]==2
 C['nonempty_import_counterexample']+=1
 atomic(a.out,dict(route='nonconvex_degree_set_exact_diagnostic',counts=C,counterexamples=examples,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_motivation='Human-corrected FOLIO story363 contains not-exactly-one elemental membership. Under bare supplied FOL this is not equivalent to at-least-two without a separate existence premise.',scope='Constructed typed diagnostic inspired by independent prose, not a trained parser or a source-authored contrast panel. Exact arbitrary degree-set DP is exponential; interval flow must not silently consume holes in allowed counts.'))
if __name__=='__main__':main()
