"""Second exact makespan decision proof with explicit disjunctive graph."""
import argparse,json
from itertools import combinations
from pathlib import Path
from time import process_time
from zipfile import ZipFile
from collections import defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import ZIP,content,instance
from research_schedbench_verified_dispatch_v512 import verify,independent

def decide(jobs,horizon):
    d=[];by=defaultdict(list);jde=[];ni=[]
    for row in jobs:
        ids=[]
        for m,p in row:
            assert p>0
            by[m].append(len(d));ids.append(len(d));d.append(p)
        jde.extend(zip(ids,ids[1:]));ni.append(ids)
    N=len(d); pairs=[(i,j) for bb in by.values() for i,j in combinations(bb,2)]
    adjacency=[0]*N
    for i,j in jde:adjacency[i]|=1<<j
    visits=0;force=0;reject=0;dead=set()
    def arc_ends(x):
        while x:
            low=x&-x;yield low.bit_length()-1;x^=low
    def time_bounds(a):
        deg=[0]*N
        for j in a:
            for i in arc_ends(j):deg[i]+=1
        work=[i for i,v in enumerate(deg) if v==0];est=[0]*N;order=[];pos=0
        while pos<len(work):
            u=work[pos];pos+=1;order.append(u)
            v=est[u]+d[u]
            for j in arc_ends(a[u]):
                est[j]=max(v,est[j]);deg[j]-=1
                if deg[j]==0:work.append(j)
        if len(order)!=N:return None
        tail=d.copy();reach=a.copy()
        for j in reversed(order):
            for k in arc_ends(a[j]):
                tail[j]=max(tail[j],d[j]+tail[k]);reach[j]|=reach[k]
        if max(a0+b for a0,b in zip(est,tail))>horizon:return None
        return est,tail,reach
    def visit(a):
        nonlocal visits,force,reject
        visits+=1
        while True:
            k=tuple(a)
            if k in dead:return None
            bounds=time_bounds(a)
            if bounds is None:dead.add(k);reject+=1;return None
            es,tail,reach=bounds
            opts=[]; forced=[]
            for x,y in pairs:
                if reach[x]>>y&1 or reach[y]>>x&1:continue
                v=es[x]+d[x]+tail[y];w=es[y]+d[y]+tail[x]
                if min(v,w)>horizon:dead.add(k);reject+=1;return None
                if v>horizon:forced.append((y,x))
                elif w>horizon:forced.append((x,y))
                else:opts.append((max(v,w),min(v,w),x,y,v,w))
            if not forced:break
            for i,j in forced:a[i]|=1<<j
            force+=len(forced)
        if not opts:return [[es[z] for z in row] for row in ni]
        _,_,x,y,v,w=max(opts)
        for i,j in ((x,y),(y,x)) if v<=w else ((y,x),(x,y)):
            next0=a.copy();next0[i]|=1<<j
            w0=visit(next0)
            if w0 is not None:return w0
        dead.add(tuple(a));return None
    ans=visit(adjacency)
    if ans is not None:assert verify(jobs,ans)==independent(jobs,ans)<=horizon
    return ans,dict(visited=visits,forced_arcs=force,rejected_nodes=reject,remembered=len(dead))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--first',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    content(a.zip,ZIP);d=json.loads(a.first.read_text());v=d['exact_optimum']
    with ZipFile(a.zip) as z:
        n=next(k for k in z.namelist() if k.endswith('/instances/ft06'))
        j=instance(z.read(n))
    start=process_time();out=[]
    for h in (v-1,v):
        proof,stats=decide(j,h);out.append(dict(target=h,feasible=proof is not None,stats=stats,checked_makespan=verify(j,proof) if proof else None))
    assert not out[0]['feasible'] and out[1]['feasible']
    atomic(a.out,dict(route='independent_disjunctive_horizon_crosscheck',case='ft06',decisions=out,elapsed_cpu_s=process_time()-start,
      notes='Exhaustively orient every unresolved machine pair. If a direction exceeds a necessary precedence-path bound, it is excluded or forced. Complete feasible orientation yields verified starts. Does not use active-schedule generation or benchmark BKS.'))
if __name__=='__main__':main()
