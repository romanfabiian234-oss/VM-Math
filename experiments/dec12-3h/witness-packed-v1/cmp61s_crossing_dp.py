"""Exact column-pattern DP for crossing witness groups under coupled quotas."""
import argparse,time,resource
from itertools import product
from random import Random
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
from cmp61s_subgroup import enumerate_mats
from cmp61s_laminar import solve as flow,score,laminar

def solve(B,R,C,groups,weights,stats=None):
 nr,nc=len(R),len(C);patterns=[];groups=[tuple(g) for g in groups]
 assert all(g for g in groups) and len(groups)==len(weights) and all(w>=0 for w in weights)
 for j,(l,h) in enumerate(C):
  ps=[]
  for bits in product((0,1),repeat=nr):
   if l<=sum(bits)<=h and all(B[i][j]==2 or B[i][j]==bits[i] for i in range(nr)):
    cost=sum(w for g,w in zip(groups,weights) if all(bits[i] for i in g))
    ps.append((bits,cost,sum(x<<i for i,x in enumerate(bits))))
  if not ps:return None
  patterns.append(ps)
 # Process most restrictive columns first, retaining original positions in packed witness.
 order=sorted(range(nc),key=lambda j:(len(patterns[j]),j));patterns=[patterns[j] for j in order]
 lower=[[0]*nr for _ in range(nc+1)];upper=[[0]*nr for _ in range(nc+1)]
 for j in range(nc-1,-1,-1):
  for i in range(nr):
   lower[j][i]=lower[j+1][i]+min(x[0][i] for x in patterns[j]);upper[j][i]=upper[j+1][i]+max(x[0][i] for x in patterns[j])
 dp={(0,)*nr:(0,0)};seen=0;trans=0;peak=1
 for j,ps in enumerate(patterns):
  nxt={};lo=lower[j+1];hi=upper[j+1]
  for counts,(cost,path) in dp.items():
   for bits,c,mask in ps:
    trans+=1;new=tuple(x+y for x,y in zip(counts,bits))
    if any(v+lo[i]>R[i][1] or v+hi[i]<R[i][0] for i,v in enumerate(new)):continue
    cand=cost+c
    if new not in nxt or cand<nxt[new][0]:nxt[new]=(cand,path|(mask<<(nr*order[j])))
  dp=nxt;seen+=len(dp);peak=max(peak,len(dp))
  if not dp:return None
 result=min(dp.values());opt,path=result
 M=[[path>>(j*nr+i)&1 for j in range(nc)] for i in range(nr)]
 assert score(M,groups,weights)==opt
 assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
 assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
 assert all(x==2 or x==y for row,mat in zip(B,M) for x,y in zip(row,mat))
 if stats is not None:stats.update(transitions=trans,states=seen,peak=peak)
 return opt,M

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);p.add_argument('--mode',choices=['small','medium'],default='small');p.add_argument('--cases',type=int,default=3000);a=p.parse_args()
 rng=Random(6105 if a.mode=='small' else 6106);C=Counter();start=time.time();cpu=time.process_time();examples=[];peak=0;dpcpu=flowcpu=0
 for k in range(a.cases):
  nr=rng.randint(2,4) if a.mode=='small' else rng.randint(4,6);nc=rng.randint(1,4) if a.mode=='small' else rng.randint(4,7)
  W=[[rng.randrange(2) for j in range(nc)] for i in range(nr)];B=[[x if rng.random()<.3 else 2 for x in row] for row in W]
  def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
  R=around([sum(r) for r in W],nc);D=around([sum(c) for c in zip(*W)],nr)
  groups=[set(rng.sample(range(nr),rng.randint(1,nr))) for _ in range(rng.randint(1,5))];weights=[rng.randint(0,5) for _ in groups]
  stats={};s=time.process_time();z=solve(B,R,D,groups,weights,stats);dpcpu+=time.process_time()-s
  assert z is not None
  C['cases']+=1;C['crossing']+=not laminar(groups);C['transitions']+=stats['transitions'];peak=max(peak,stats['peak'])
  if a.mode=='small':
   mats=enumerate_mats(B,R,D);truth=min(score(M,groups,weights) for M in mats);assert z[0]==truth
   C['brute_exact_checks']+=1
  elif laminar(groups):
   s=time.process_time();f=flow(B,R,D,groups,weights);flowcpu+=time.process_time()-s;assert f[0]==z[0];C['laminar_flow_checks']+=1
  else:
   # Every exact arbitrary-group optimum dominates the sum of each independent optimum.
   from cmp61s_subgroup_flow import solve as single
   lower=sum(w*single(B,R,D,g)[0] for g,w in zip(groups,weights));assert lower<=z[0]
   C['strict_joint_gap']+=lower<z[0]
 # Simple crossing counterexample: middle row must join one of two fixed endpoints.
 B=[[1,0],[2,2],[0,1]];R=[(1,1)]*3;D=[(0,3)]*2;G=[{0,1},{1,2}]
 z=solve(B,R,D,G,[1,1]);assert z[0]==1
 examples.append(dict(B=B,R=R,C=D,groups=[sorted(g) for g in G],individual_minima=[0,0],joint_minimum=z[0],world=z[1]))
 atomic(a.out,dict(route='crossing_group_exact_dp_'+a.mode,counts=C,peak_states=peak,dp_cpu_s=dpcpu,laminar_flow_cpu_s=flowcpu,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counterexamples=examples,scope='Exact bounded finite count-state DP for arbitrary nonempty row groups, all original cell and degree quotas. Exponential state growth; not a model or general scalable theorem prover.'))
if __name__=='__main__':main()
