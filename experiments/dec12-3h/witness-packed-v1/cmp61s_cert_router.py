"""Exact objective lower/upper certificates before expensive arbitrary-group DP."""
import argparse,time,resource
from random import Random
from pathlib import Path
from functools import lru_cache
from collections import Counter
from experiment_queue import atomic
from cmp61s_laminar import solve as flow,score,laminar
from cmp61s_crossing_dp import solve as dp

def certificate(B,R,C,groups,weights,mode='partition'):
 # Weighted duplicates are semantically one term; zero weights do not constrain objective.
 merged={}
 for g,w in zip(groups,weights):
  if w:merged[frozenset(g)]=merged.get(frozenset(g),0)+w
 G=list(merged);W=[merged[g] for g in G];n=len(G);bounds={0:0};upper=None;witness=None;calls=0
 for mask in range(1,1<<n):
  if mode=='single' and mask.bit_count()!=1:continue
  gs=[G[i] for i in range(n) if mask>>i&1]
  if not laminar(gs):continue
  ws=[W[i] for i in range(n) if mask>>i&1];z=flow(B,R,C,gs,ws);calls+=1
  if z is None:return None
  value=score(z[1],G,W)
  if upper is None or value<upper:upper=value;witness=z[1]
  bounds[mask]=z[0]
 if n==0:
  z=flow(B,R,C,[set(range(len(R)))],[0]);return None if z is None else (0,0,z[1],1)
 @lru_cache(None)
 def lower(mask):
  if mask==0:return 0
  bit=mask&-mask;best=-1;sub=mask
  while sub:
   if sub&bit and sub in bounds:best=max(best,bounds[sub]+lower(mask^sub))
   sub=(sub-1)&mask
  return best
 low=lower((1<<n)-1);assert low<=upper
 return low,upper,witness,calls

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);p.add_argument('--cases',type=int,default=100);p.add_argument('--seed',type=int,default=6110);a=p.parse_args()
 rng=Random(a.seed);C=Counter();timings=Counter();start=time.time();cpu=time.process_time();peak=0;gap_examples=[]
 for k in range(a.cases):
  nr=rng.randint(4,6);nc=rng.randint(4,7);W=[[rng.randrange(2) for j in range(nc)] for i in range(nr)]
  known=.35 if k%2 else .1;B=[[x if rng.random()<known else 2 for x in row] for row in W]
  def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
  R=around([sum(r) for r in W],nc);D=around([sum(c) for c in zip(*W)],nr)
  while True:
   groups=[set(rng.sample(range(nr),rng.randint(1,nr))) for _ in range(rng.randint(3,5))]
   if not laminar(groups):break
  weights=[rng.randint(1,5) for _ in groups]
  stats={};s=time.process_time();z=dp(B,R,D,groups,weights,stats);base=time.process_time()-s;timings['dp_cpu_s']+=base;peak=max(peak,stats['peak']);assert z
  certs={}
  for mode in ('single','partition'):
   s=time.process_time();c=certificate(B,R,D,groups,weights,mode);elapsed=time.process_time()-s;certs[mode]=c
   assert c and c[0]<=z[0]<=c[1]
   exact=c[0]==c[1];C[mode+'_certified']+=exact;C[mode+'_flow_calls']+=c[3]
   if exact:assert z[0]==c[0]
   timings[mode+'_certificate_cpu_s']+=elapsed
   timings[mode+'_routed_cpu_s']+=elapsed+(0 if exact else base)
  assert certs['single'][0]<=certs['partition'][0] and certs['partition'][1]<=certs['single'][1]
  C['stronger_lower_bound']+=certs['single'][0]<certs['partition'][0]
  C['strict_joint_gap']+=certs['single'][0]<z[0];C['cases']+=1
  if certs['partition'][0]<certs['partition'][1] and len(gap_examples)<3:gap_examples.append(dict(B=B,R=R,C=D,groups=[sorted(g) for g in groups],weights=weights,lower=certs['partition'][0],optimum=z[0],upper=certs['partition'][1]))
 atomic(a.out,dict(route='exact_laminar_partition_certificate_router',seed=a.seed,counts=C,timings=timings,peak_dp_states=peak,gap_examples=gap_examples,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Exact certificate only when lower equals verified witness upper; otherwise full exact DP. Routed times add measured certificate and DP times on same fixtures, not an independent serving benchmark. Synthetic typed inputs, not language learning.'))
if __name__=='__main__':main()
