"""Untouched three-way public-API latency replication for packed exact DP."""
import argparse,time,json,statistics,random,resource,hashlib
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
from cmp61s_serving import cases
from cmp61s_oracle_api import minimum_shared_sum as historical
from d12s_witness_optin import minimum_shared_sum as stable
from d12s_packed_dp import minimum_shared_sum as packed

def q(xs,v):return sorted(xs)[int(v*(len(xs)-1))]
def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--cases',type=int,default=600);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();start=time.time();cpu=time.process_time();rng=random.Random(a.seed+117);C=Counter();rows=[];digest=hashlib.sha256();routes={'historical':historical,'stable':stable,'packed':packed}
 for k,args in enumerate(cases(a.seed,a.cases)):
  digest.update(json.dumps(args).encode());times={name:[]for name in routes};answers=[]
  for rep in range(a.repeats):
   order=list(routes);rng.shuffle(order)
   for name in order:
    t=time.process_time_ns();z=routes[name](*args);times[name].append((time.process_time_ns()-t)/1e9);assert z['status']in('exact','infeasible');answers.append((z['status'],z.get('value')));C[name+'_'+z.get('backend','none')]+=1
  assert len(set(answers))==1;C['identical_answer_cases']+=1;rows.append(dict(i=k,**{name:statistics.median(v)for name,v in times.items()}))
 totals={name:sum(r[name]for r in rows)for name in routes};latency={name:dict(median_s=statistics.median(r[name]for r in rows),p95_s=q([r[name]for r in rows],.95),p99_s=q([r[name]for r in rows],.99),observed_max_s=max(r[name]for r in rows))for name in routes};comparisons={}
 for base in('historical','stable'):
  boots=[]
  for _ in range(1500):
   sample=rng.choices(rows,k=len(rows));boots.append(sum(r[base]for r in sample)/sum(r['packed']for r in sample))
  comparisons[base+'_vs_packed']=dict(aggregate_speedup=totals[base]/totals['packed'],median_paired_speedup=statistics.median(r[base]/r['packed']for r in rows),faster_cases=sum(r['packed']<r[base]for r in rows),aggregate_case_bootstrap95=[q(boots,.025),q(boots,.975)])
 a.out.with_suffix('.rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');atomic(a.out,dict(route='paired_packed_dp_public_serving',counts=C,seed=a.seed,repeats=a.repeats,case_sha256=digest.hexdigest(),totals_cpu_s=totals,latency=latency,comparisons=comparisons,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Frozen carry-free packing, unchanged default gated routing, fresh seed before measurement. Identical synthetic typed inputs; randomized route order, median repeated CPU percase. Bootstrap is descriptive case-level uncertainty. Observed p99/max are samples, not hard bounds. No neural accuracy/model-size claim.'))
if __name__=='__main__':main()
