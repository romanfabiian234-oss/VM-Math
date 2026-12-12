"""Semantics-preserving fixed-cell folding before per-column laminar min-cost flow."""
import argparse,time,resource
from random import Random
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
from cmp61s_laminar import laminar,score
from cmp61s_subgroup_flow import Network
from cmp61s_subgroup import enumerate_mats
from cmp61s_crossing_dp import solve as dp

def solve(B,R,C,groups,weights):
 nr,nc=len(R),len(C);groups=[frozenset(g) for g in groups]
 assert all(g and g<=set(range(nr)) for g in groups) and len(groups)==len(weights)
 assert all(isinstance(w,int) and w>=0 for w in weights)
 constant=0;families=[];costs=[];stats=Counter()
 for j in range(nc):
  w={}
  for g,value in zip(groups,weights):
   if not value:continue
   if any(B[i][j]==0 for i in g):stats['zero_terms']+=1;continue
   U=frozenset(i for i in g if B[i][j]==2)
   if not U:constant+=value;stats['constant_terms']+=1
   else:w[U]=w.get(U,0)+value;stats['linear_terms' if len(U)==1 else 'residual_terms']+=1
  if not laminar(w):return dict(status='unsupported_crossing',stats=stats)
  family=sorted(set(w)|{frozenset(range(nr))}|{frozenset([i]) for i in range(nr)},key=lambda g:(len(g),tuple(sorted(g))))
  families.append(family);costs.append(w)
 nodes={};nextid=nr
 for j,family in enumerate(families):
  for g in family:nodes[j,g]=nextid;nextid+=1
 col0=nextid;s=col0+nc;t=s+1;ss=s+2;tt=s+3
 N=Network(tt+1);bal=[0]*(t+1);cells=[]
 def bound(u,v,l,h):
  assert 0<=l<=h
  bal[u]-=l;bal[v]+=l;return N.edge(u,v,h-l)
 for i,(l,h) in enumerate(R):bound(s,i,l,h)
 root=frozenset(range(nr))
 for j,((l,h),family,w) in enumerate(zip(C,families,costs)):
  bound(col0+j,t,l,h)
  for g in family:
   target=col0+j if g==root else nodes[j,min((x for x in family if g<x),key=len)]
   u=nodes[j,g];N.edge(u,target,len(g)-1);N.edge(u,target,1,w.get(g,0))
 for i,row in enumerate(B):
  for j,b in enumerate(row):
   if b:
    l=int(b==1);edge=bound(i,nodes[j,frozenset([i])],l,1);cells.append((i,j,l,edge))
 N.edge(t,s,nr*nc);want=0
 for i,b in enumerate(bal):
  if b>0:N.edge(ss,i,b);want+=b
  if b<0:N.edge(i,tt,-b)
 opt=N.mincost(ss,tt,want)
 if opt is None:return dict(status='infeasible',stats=stats)
 M=[[0]*nc for _ in R]
 for i,j,l,(u,k) in cells:
  e=N.a[u][k];M[i][j]=l+N.a[e[0]][e[1]][2]
 opt+=constant
 assert opt==score(M,groups,weights)
 assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
 assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
 assert all(x==2 or x==y for row,mat in zip(B,M) for x,y in zip(row,mat))
 return dict(status='exact',value=opt,world=M,stats=stats)

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);p.add_argument('--mode',choices=['small','medium'],default='small');p.add_argument('--cases',type=int,default=6000);p.add_argument('--seed',type=int,default=6120);a=p.parse_args()
 rng=Random(a.seed);C=Counter();timings=Counter();start=time.time();cpu=time.process_time();folds=Counter()
 for k in range(a.cases):
  nr=rng.randint(2,4) if a.mode=='small' else rng.randint(4,6);nc=rng.randint(1,4) if a.mode=='small' else rng.randint(4,7)
  world=[[rng.randrange(2) for j in range(nc)] for i in range(nr)];known=.1 if k%2 else .6
  B=[[x if rng.random()<known else 2 for x in row] for row in world]
  def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
  if k%3:R=around([sum(r) for r in world],nc);D=around([sum(c) for c in zip(*world)],nr)
  else:
   def bounds(limit,n):return [tuple(sorted(rng.choices(range(limit+1),k=2))) for _ in range(n)]
   R=bounds(nc,nr);D=bounds(nr,nc)
  G=[set(rng.sample(range(nr),rng.randint(1,nr))) for _ in range(rng.randint(1,5))];W=[rng.randint(0,5) for _ in G]
  s=time.process_time();z=solve(B,R,D,G,W);elapsed=time.process_time()-s;timings['compiler_cpu_s']+=elapsed
  C['cases']+=1;C['original_crossing']+=not laminar(G);C[z['status']]+=1;folds.update(z['stats'])
  s=time.process_time()
  if a.mode=='small':
   mats=enumerate_mats(B,R,D);truth=min((score(M,G,W) for M in mats),default=None)
  else:
   ref=dp(B,R,D,G,W);truth=None if ref is None else ref[0]
  baseline=time.process_time()-s;timings['reference_cpu_s']+=baseline
  timings['routed_cpu_s']+=elapsed+(baseline if z['status']=='unsupported_crossing' else 0)
  if z['status']=='exact':assert z['value']==truth;C['verified_exact']+=1
  elif z['status']=='infeasible':assert truth is None
  else:C['fallback']+=1
 # Deliberately difficult branch-and-bound family becomes linear after fixed-cell folding.
 stress=[]
 for nc in [4,8,12,16,32,64]:
  m=nc//2;B=[[int(j<m) for j in range(nc)],[2]*nc,[int(j>=m) for j in range(nc)]]
  s=time.process_time();z=solve(B,[(m,m)]*3,[(1,2)]*nc,[{0,1},{1,2}],[1,1]);elapsed=time.process_time()-s
  assert z['status']=='exact' and z['value']==m
  stress.append(dict(columns=nc,optimum=m,cpu_s=elapsed))
 atomic(a.out,dict(route='fixed_cell_laminar_compiler_'+a.mode,seed=a.seed,counts=C,folds=folds,timings=timings,stress=stress,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Exact constant/zero/linear folding under explicitly fixed cells; per-column residual groups must be laminar. Other crossing cases explicitly fall back to exact DP. Synthetic typed inputs only; no language fit.'))
if __name__=='__main__':main()
