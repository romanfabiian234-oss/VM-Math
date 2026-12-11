"""Reachability plus forward-closure receipt for exact Pareto scheduling."""
import argparse
from bisect import bisect_right
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic
from research_release_precedence_v497 import masks,dp,brute

def certificate(jobs,arcs):
    n=len(jobs);last=(1<<n)-1;pre=masks(n,arcs)
    candidates={0:[(0,0,-1,-1,-1)]};proof={}
    for s in range(last+1):
        if s not in candidates:continue
        points=candidates.pop(s);out=[];cost=None
        for x in sorted(points):
            if cost is None or x[1]<cost:cost=x[1];out.append(x)
        proof[s]=out
        for i,(p,r,d,w) in enumerate(jobs):
            if s>>i&1 or pre[i]&s!=pre[i]:continue
            v=s|1<<i
            for k,(t,c,ps,pi,pj) in enumerate(out):
                u=max(t,r)+p;z=c+w*max(0,u-d)
                candidates.setdefault(v,[]).append((u,z,s,k,i))
    return proof

def check(jobs,arcs,proof):
    n=len(jobs);last=(1<<n)-1;pr=masks(n,arcs)
    if proof.get(0)!=[(0,0,-1,-1,-1)]:return False,None
    if not all(type(s)==int and 0<=s<=last and states for s,states in proof.items()):return False,None
    times={}
    for s,states in proof.items():
        times[s]=[]
        past=-1;cost=float('inf')
        for t,c,mask,j,i in states:
            if any(type(k)!=int for k in (t,c,mask,j,i)) or t<=past or c>=cost or min(t,c)<0:return False,None
            times[s].append(t);past=t;cost=c
            if not s:continue
            if not (0<=i<n and 0<=mask<s and mask==(s^(1<<i)) and pr[i]&mask==pr[i]):return False,None
            parents=proof.get(mask,())
            if not (0<=j<len(parents)):return False,None
            t0,c0,*_=parents[j];p,r,d,w=jobs[i]
            if t!=max(t0,r)+p or c!=c0+w*max(0,t-d):return False,None
    for s,states in proof.items():
        for i,(p,r,d,w) in enumerate(jobs):
            if s>>i&1 or pr[i]&s!=pr[i]:continue
            s1=s|1<<i
            if s1 not in proof:return False,None
            for t,c,*_ in states:
                t1=max(t,r)+p;c1=c+w*max(0,t1-d)
                h=bisect_right(times[s1],t1)-1
                if h<0 or proof[s1][h][1]>c1:return False,None
    return True,proof[last][-1][1] if last in proof else None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(498);invalid=0;valid=0;infeas=0;states=0
    for k in range(540):
        n=rng.randint(3,7);jobs=tuple((rng.randint(1,8),rng.randint(0,18),rng.randint(0,34),rng.randint(1,7)) for j in range(n))
        arcs=tuple((i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.17)
        if k%19==0:arcs+=((0,n-1),(n-1,0))
        expected=brute(jobs,arcs)
        proof=certificate(jobs,arcs);good,z=check(jobs,arcs,proof)
        assert good and z==(expected[0] if expected else None)
        valid+=1;infeas+=expected is None;states+=sum(map(len,proof.values()))
        live=sorted(set(proof)-{0})
        if live:
            last1=live[-1];node=proof[last1][0];tok=dict(proof)
            tok[last1]=[(node[0],node[1]+1,*node[2:]),*proof[last1][1:]]
            assert not check(jobs,arcs,tok)[0];invalid+=1
            # Remove entire reachable state (certificate now missing a required image).
            tok=dict(proof);tok.pop(last1)
            assert not check(jobs,arcs,tok)[0];invalid+=1
    n=16
    jobs=tuple((rng.randint(1,12),rng.randint(0,28),rng.randint(0,72),rng.randint(1,9)) for j in range(n))
    arcs=tuple((i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.065)
    t=process_time();proof=certificate(jobs,arcs);prep=(process_time()-t)*1000
    t=process_time();ok,z=check(jobs,arcs,proof);ver=(process_time()-t)*1000
    assert ok and dp(jobs,arcs)[0][1]==z
    atomic(a.out,dict(route='reachable_closed_pareto_receipt',verified=valid,closed_infeasible=infeas,
      reachable_points_checked=states,corrupted_proofs_rejected=invalid,
      scaled={'n':n,'pending_free_proof_nodes':sum(map(len,proof.values())),'score':z,'construction_cpu_ms':prep,'verification_cpu_ms':ver},
      notes='Coverage and reachability prove no optimum omitted. Proof remains exponential in jobs in worst cases; no complexity or natural-language inference claim.'))
if __name__=='__main__':main()
