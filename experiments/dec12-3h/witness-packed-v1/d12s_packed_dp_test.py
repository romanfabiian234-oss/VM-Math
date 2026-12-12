"""Exact old/new status, tie witness, operation count and independent world tests."""
import argparse,time,resource,random
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
import d12s_witness_optin as old
import d12s_packed_dp as new
from cmp61s_nonconvex import brute

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();start=time.time();cpu=time.process_time();C=Counter();rng=random.Random(120504)
 for j in range(12000):
  nr=rng.randint(1,4);nc=rng.randint(1,5);B=[rng.choices((0,1,2),weights=(1,1,5),k=nc)for i in range(nr)];R=[rng.sample(range(nc+1),rng.randint(1,nc+1))for i in range(nr)];S=[rng.sample(range(nr+1),rng.randint(1,nr+1))for k in range(nc)];G=[rng.sample(range(nr),rng.randint(1,nr))for i in range(rng.randint(1,5))];W=[rng.randint(0,7)for g in G];kw={}
  if j%3==0:kw=dict(state_budget=rng.randrange(0,100),transition_budget=rng.randrange(0,500),pattern_budget=rng.randrange(0,80))
  x=old.domain_dp(B,R,S,G,W,'set',**kw);y=new.domain_dp(B,R,S,G,W,'set',**kw);assert x==y,(j,x,y);C['same_entire_dp_result_including_tie_world_and_budgets']+=1
  if nr*nc<=12 and j<6000:
   truth=brute(B,list(map(set,R)),list(map(set,S)),G,W)
   if y['status']=='exact':assert y['value']==truth
   if y['status']=='infeasible':assert truth is None
   if not kw:assert y['status']==('infeasible'if truth is None else'exact')
   C['independent_full_world_checks']+=1
  if j<1000:
   for policy in('gated','flow'):
    x=old.minimum_shared_sum(B,R,S,G,W,'set',policy=policy,**kw);y=new.minimum_shared_sum(B,R,S,G,W,'set',policy=policy,**kw);assert x==y;C['same_public_policy_result']+=1
 atomic(a.out,dict(route='packed_integer_exact_dp_property_test',counts=C,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Packed state is a bijection of row counts under radix > number of columns, so addition is carry-free. Exact holes, transition/state/pattern budgets, and tie witnesses unchanged. Routing unchanged. This is correctness, not a latency or neural quality result.'))
if __name__=='__main__':main()
