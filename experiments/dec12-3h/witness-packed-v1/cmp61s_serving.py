"""Independent paired serving benchmark; routes never receive reference optima."""
import argparse,time,resource,json,hashlib,statistics
from pathlib import Path
from random import Random
from collections import Counter,defaultdict
from experiment_queue import atomic
from cmp61s_crossing_dp import solve as dp
from cmp61s_partial_compile import solve as compile_flow
from cmp61s_cert_router import certificate

def run(case,route):
 B,R,C,G,W=case
 if route in ('fold','hybrid'):
  z=compile_flow(B,R,C,G,W)
  if z['status']=='exact':return z['value'],'fold_exact'
  if z['status']=='infeasible':return None,'fold_infeasible'
 if route in ('single','hybrid'):
  z=certificate(B,R,C,G,W,'single')
  if z is None:return None,'certificate_infeasible'
  if z[0]==z[1]:return z[0],'certificate_exact'
 z=dp(B,R,C,G,W);return (None if z is None else z[0]),'dp_fallback'

def cases(seed,n):
 rng=Random(seed)
 for k in range(n):
  nr=rng.randint(3,6);nc=rng.randint(4,7)
  world=[[rng.randrange(2) for j in range(nc)] for i in range(nr)];known=[.05,.3,.75][k%3]
  B=[[x if rng.random()<known else 2 for x in row] for row in world]
  def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
  if k%4:
   R=around([sum(r) for r in world],nc);C=around([sum(c) for c in zip(*world)],nr)
  else:
   def bounds(limit,n):return [tuple(sorted(rng.choices(range(limit+1),k=2))) for _ in range(n)]
   R=bounds(nc,nr);C=bounds(nr,nc)
  G=[sorted(rng.sample(range(nr),rng.randint(1,nr))) for _ in range(rng.randint(1,6))];W=[rng.randint(0,5) for _ in G]
  yield B,R,C,G,W

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',type=int,default=300);p.add_argument('--seed',type=int,default=6122);a=p.parse_args()
 routes=['dp','fold','single','hybrid'];rng=Random(a.seed+10000);C=Counter();timings=Counter();path_counts=defaultdict(Counter);records=[];start=time.time();cpu=time.process_time();digest=hashlib.sha256()
 for index,case in enumerate(cases(a.seed,a.cases)):
  digest.update(json.dumps(case,separators=(',',':')).encode());order=routes[:];rng.shuffle(order);ans={};row={'index':index}
  for route in order:
   s=time.process_time();ans[route],path=run(case,route);elapsed=time.process_time()-s
   timings[route+'_cpu_s']+=elapsed;row[route]=elapsed;path_counts[route][path]+=1
  assert len(set(ans.values()))==1,(index,ans)
  C['cases']+=1;C['feasible']+=ans['dp'] is not None;records.append(row)
 ratios={}
 for route in routes[1:]:
  ratios[route]=dict(total_speed_ratio=timings['dp_cpu_s']/timings[route+'_cpu_s'],faster_cases=sum(r[route]<r['dp'] for r in records),median_cpu_s=statistics.median(r[route] for r in records))
 # Keep timing details for paired root-level inspection; no outcomes or labels are supplied to routes.
 a.out.with_suffix('.timings.json').write_text(json.dumps(records))
 atomic(a.out,dict(route='independent_exact_serving_routes',seed=a.seed,cases_sha256=digest.hexdigest(),counts=C,timings=timings,ratios=ratios,paths=dict(path_counts),cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Randomized paired route order on one untouched seed with known-cell density shift and infeasible systems. Actual route execution includes fallback time; no reference values available to route decisions. Synthetic typed data only; this is not raw-language quality.'))
if __name__=='__main__':main()
