"""Construct feasible schedules and verify across canonical and prose-label domains."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from zipfile import ZipFile
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,ZIP,parse,content,instance,numeric_lower
from research_schedbench_permutation_v511 import bind

def dispatch(jobs,style):
    free=defaultdict(int);heads=[0]*len(jobs);jt=heads.copy();remain=[sum(t for k,t in row) for row in jobs]
    starts=[[] for row in jobs]
    for _ in range(sum(map(len,jobs))):
        cand=[]
        for i,j in enumerate(jobs):
            k=heads[i]
            if k==len(j):continue
            m,p=j[k];s=max(jt[i],free[m])
            key=(s+p,s,-remain[i]) if style==0 else ((s,-remain[i],p) if style==1 else (s,p,-remain[i]))
            cand.append((key,i,m,p,s))
        _,i,m,p,s=min(cand);starts[i].append(s);heads[i]+=1;free[m]=jt[i]=s+p;remain[i]-=p
    return starts
def verify(jobs,starts):
    if len(jobs)!=len(starts) or list(map(len,jobs))!=list(map(len,starts)):return None
    pool=defaultdict(list); end=0
    for a,st in zip(jobs,starts):
        t0=0
        for (m,t),s in zip(a,st):
            if type(s)!=int or s<t0:return None
            t0=s+t;pool[m].append((s,t0));end=max(end,t0)
    for v in pool.values():
        e=0
        for s,t in sorted(v):
            if s<e:return None
            e=t
    return end

def independent(jobs,starts):
    points=defaultdict(Counter);finish=0
    for job,row in zip(jobs,starts,strict=True):
        ends=[s+p for (k,p),s in zip(job,row,strict=True)]
        if any(p>q for p,q in zip(ends,row[1:])) or min(row)<0:return None
        for (k,p),s,t in zip(job,row,ends,strict=True):
            points[k][s]+=1;points[k][t]-=1
        finish=max(finish,max(ends))
    for ls in points.values():
        occupancy=0
        for s in sorted(ls):
            occupancy+=ls[s]
            if occupancy not in (0,1):return None
        if occupancy:return None
    return finish

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--aligned',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rows={x['source_instance']:x for x in [json.loads(l) for l in content(a.bench,SHA).splitlines()] if x['source_family']=='JSPLib'}
    content(a.zip,ZIP);shared=json.loads(a.aligned.read_text())['aligned']; assert len(shared)==150
    groups=defaultdict(list);fail=Counter(); beats=[]
    with ZipFile(a.zip) as z:
        archive=next(n for n in z.namelist() if n.endswith('/instances.json')).rsplit('/',1)[0]
        meta={x['name']:x for x in json.loads(z.read(archive+'/instances.json'))}
        for name,t in shared.items():
            a0=instance(z.read(archive+'/'+meta[t['canonical_root']]['path']));r=rows[name];d0,er=parse(r['problem_text']);assert not er
            cert,er,dup=bind(a0,d0);assert cert and not er
            f,line=cert;style_data=[]
            for style in range(3):
                cand=dispatch(a0,style);q=verify(a0,cand)
                assert q is not None and q==independent(a0,cand) and q>=numeric_lower(a0)
                moved=[cand[crow] for _,crow in line]
                assert q==independent(d0,moved)==verify(d0,moved)
                style_data.append((q,cand))
            z0,can=min(style_data)
            wrong=verify(d0,can)
            if wrong is None:
                assert independent(d0,can) is None
                fail['direct_unmapped_jobs_infeasible']+=1
            else:fail['direct_unmapped_jobs_accidentally_feasible']+=1
            # Two small corrupted schedules distinguish incomplete feasibility checks.
            copy=[rr[:] for rr in can];copy[0][1]=copy[0][0]
            assert verify(a0,copy) is None and independent(a0,copy) is None
            fail['same_job_overlap_rejected']+=1
            grp=r['difficulty'];bks=t['bks']
            groups[grp].append((z0,bks,style_data[0][0]))
            if z0<bks:beats.append({'id':name,'verified_upper':z0,'published_bks':bks})
    total=sum(len(v) for v in groups.values())
    atomic(a.out,dict(route='schedbench_verified_greedy_upper_bounds',n=total,stress=dict(fail),
      by_difficulty={k:dict(roots=len(v),equal_reported_best=sum(w==q for w,q,f in v),mean_relative_gap=sum(w/q-1 for w,q,f in v)/len(v),
       diversified_dispatch_helps=sum(w<f for w,q,f in v)) for k,v in groups.items()},
      below_reported_bks=beats,
      notes='Deterministic dispatch gives a validated feasible upper bound, not an independent optimum claim. Verified canonical and relabeled operation rows via separate interval/sweep checkers. Direct row position is not a semantic binding. Source prose and raw operation matrices not redistributed.'))
if __name__=='__main__':main()
