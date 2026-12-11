"""Reconcile duplicate step headings and zero-duration events, without permissive guessing."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from collections import Counter,defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,ZIP,PAT,STEPS,content,instance,numeric_lower
from research_schedbench_permutation_v511 import bind
from research_schedbench_verified_dispatch_v512 import dispatch

def edges(s,allow_zero):
    # Only exact repeated headings are nonsemantic. A mismatched heading remains a gate failure.
    s,n=re.subn(r'\bStep\s+(\d+)\s*:\s*(?=Step\s+\1\b)','',s,flags=re.I)
    matches=PAT.findall(s)
    if not matches or [x[0] for x in matches]!=STEPS.findall(s):return None,n
    out=[];units=set()
    for ix,m,p,u in matches:
        k=int(ix);v=int(p)
        if not v and not allow_zero:return None,n
        if k==1:out.append([])
        if not out or k!=1+len(out[-1]):return None,n
        out[-1].append((' '.join(m.lower().split()),v))
        units.add(u.lower().rstrip('s'))
    return (out if len(units)==1 else None),n

def occupancy(jobs,starts):
    event=defaultdict(Counter);e=0
    for job,row in zip(jobs,starts,strict=True):
        last=0
        for (m,p),t in zip(job,row,strict=True):
            if type(t)!=int or t<last:return None
            last=t+p;e=max(e,last)
            event[m][t]+=1;event[m][t+p]-=1 # zero cancels exactly at a point
    for m,ser in event.items():
        live=0
        for t in sorted(ser):
            live+=ser[t]
            if live not in (0,1):return None
        assert live==0
    return e

def halfopen(jobs,starts):
    intervals=defaultdict(list);e=0
    for job,row in zip(jobs,starts,strict=True):
        last=0
        for (m,p),t in zip(job,row,strict=True):
            if type(t)!=int or t<last:return None
            last=t+p;e=max(e,last)
            if p:intervals[m].append((t,t+p))
    if any(x[1]>y[0] for it in intervals.values() for x,y in zip(sorted(it),sorted(it)[1:])):return None
    return e

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    R={r['source_instance']:r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='JSPLib'}
    content(a.zip,ZIP);cases={}
    with ZipFile(a.zip) as z:
        prefix=next(x for x in z.namelist() if x.endswith('/instances.json')).rsplit('/',1)[0]
        meta={r['name']:r for r in json.loads(z.read(prefix+'/instances.json'))}
        for k in ('ft06','orb07'):
            m=meta[k];can=instance(z.read(prefix+'/'+m['path']))
            nzero=sum(p==0 for j in can for _,p in j)
            data,n=edges(R[k]['problem_text'],allow_zero=bool(nzero))
            if data is None:
                cases[k]=dict(reconciled=False,canonical_zero=nzero,normalized_headers=n);continue
            matched,why,dup=bind(can,data)
            if not matched:
                cases[k]=dict(reconciled=False,canonical_zero=nzero,normalized_headers=n,error=why);continue
            _,map0=matched;s=[dispatch(can,t) for t in range(3)]
            scores=[halfopen(can,j) for j in s]
            assert all(q is not None and q==occupancy(can,z) and q==halfopen(data,[z[i] for _,i in map0])
                for q,z in zip(scores,s))
            cases[k]=dict(reconciled=True,canonical_zero=nzero,normalized_headers=n,canonical_optimal=m['optimum'],
              benchmark_bks=R[k]['bks'],computed_feasible_upper=min(scores),simple_lower=numeric_lower(can))
    demo_jobs=[[(0,6)],[(0,0),(1,3)]]
    assert halfopen(demo_jobs,[[0],[3,3]])==occupancy(demo_jobs,[[0],[3,3]])==6
    assert halfopen(demo_jobs,[[0],[3,2]]) is None and occupancy(demo_jobs,[[0],[3,2]]) is None
    atomic(a.out,dict(route='strict_canonical_scheduling_edge_cases',cases=cases,
      empty_interval_rule='Zero duration consumes no resource under explicit half-open time; its start still orders successors.',
      notes='Only exact duplicate headings matching their following ordinal normalized. Zero admitted only if independently present in canonical matrix. Never infer source optimum from greedy upper.'))
if __name__=='__main__':main()
