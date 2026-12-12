"""Exact adaptive and fixed-cost clarification for hypothetical, complete, truthful reference oracles.

A query (t,j) asks whether ordered operand t used source j. Costs P=1 and R=1 or 2.
Signed polynomial equality is required at termination. No numerical probe allowed.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from fractions import Fraction
import argparse,hashlib,json
import d12xa3_family as F
P=F.P
assert P.H(Path(F.__file__))=='ac89044f99f9a2a60958cef13149374e5fbacf8f7a93f0689d31a503a9207a7a'
CASES='910d3b71ca40ee8ba5fc34f4b6aa9b1ce8db35d422ae482e4cf925ee81092e81'

def main_case(t,r_cost,graph=False,cert=False):
    if r_cost not in (1,2):raise ValueError('cost')
    price=lambda q:r_cost if q[1]>=t.n else 1
    full=t.all
    raw=tuple((q,price(q),m) for q,m in t.Q.items())
    # Equal partitions need one representative only for optimal policies.
    unique={}
    for q,c,m in raw:
        k=min(m,m^full)
        unique[k]=min(unique.get(k,(c,q,m)),(c,q,m))
    pool=tuple(sorted((q,c,m) for c,q,m in unique.values()))
    if len(pool)>10:raise ValueError('query budget')
    peers=tuple(1<<i for i in range(len(t.X))) if graph else t.peers
    classes=tuple(sorted(set(peers)))
    @lru_cache(None)
    def conflict(b):
        n=b.bit_count()
        return (n*n-sum((s&b).bit_count()**2 for s in classes))//2
    def solved(b):
        return b&peers[(b&-b).bit_length()-1]==b
    @lru_cache(None)
    def opt(b):
        # Scores: minimum worst cost, separately minimum sum of leaf costs over graphs.
        if solved(b):return 0,0,None,None
        worst=[];total=[]
        for q,c,m in pool:
            a=b&m;d=b^a
            if not a or not d:continue
            L=opt(a);R=opt(d)
            worst.append((c+max(L[0],R[0]),q))
            total.append((c*b.bit_count()+L[1]+R[1],q))
        v,q=min(worst);w,p=min(total)
        return v,w,q,p
    def heuristic(b,how):
        if solved(b):return 0,0
        splits=[]
        for q,c,m in raw:
            a=b&m;d=b^a
            if not a or not d:continue
            if how=='first':s=0
            elif how=='balance':s=a.bit_count()*d.bit_count()
            else:s=conflict(b)-conflict(a)-conflict(d)
            # Integer 2/c gives the same exact ordering as per-unit gain.
            splits.append((-s*(2//c),q,c,a,d))
        neg,q,c,a,d=min(splits)
        l=heuristic(a,how);r=heuristic(d,how)
        return c+max(l[0],r[0]),c*b.bit_count()+l[1]+r[1]
    def tree(b):
        if solved(b):return b
        q=opt(b)[2]
        a=b&t.Q[q]
        return [q,tree(a),tree(b^a)]
    # A fixed set works iff it hits every pairwise difference between distinct classes.
    codes=[sum(1<<h for h,(_,_,mask) in enumerate(pool) if mask>>i&1) for i in range(len(t.X))]
    assert len(set(codes))==len(t.X)
    needs=frozenset(ci^cj for i,ci in enumerate(codes) for j,cj in enumerate(codes[:i]) if peers[i]!=peers[j])
    @lru_cache(None)
    def cover(unmet):
        if not unmet:return 0,()
        k=min(unmet,key=lambda e:(e.bit_count(),e))
        choices=[]
        for h,(q,c,m) in enumerate(pool):
            if k>>h&1:
                v,sel=cover(frozenset(e for e in unmet if not e>>h&1))
                choices.append((v+c,tuple(sorted((q,)+sel))))
        return min(choices)
    worst,total,_,_=opt(full)
    fixed,where=cover(needs)
    assert 0<=total<=worst*len(t.X)<=fixed*len(t.X)
    ans=dict(worst=worst,fixed=fixed,total=total)
    for name in ('balance','pair','first'):
        v,w=heuristic(full,name)
        assert v>=worst and w>=total
        ans[name]=v;ans[name+'_total']=w
    if cert:ans.update(tree=tree(full),subset=where,assignments=t.X,classes=peers,queries=pool)
    opt.cache_clear();cover.cache_clear();conflict.cache_clear()
    return ans

def run():
    h=hashlib.sha256(); results=defaultdict(Counter); totals=defaultdict(Counter); witness={}; folds=defaultdict(Counter)
    detail=hashlib.sha256()
    for x,steps in F.transcripts():
        kind,t=F.admitted(x,steps)
        if t is None:continue
        h.update(F.line(x,steps))
        cases=[]
        for r in (1,2):
            z=main_case(t,r);g=main_case(t,r,True)
            assert z['worst']<=g['worst'] and z['fixed']<=g['fixed'] and z['total']<=g['total']
            cases.append((z,g))
            key=str(r)+'_'+str(len(steps))
            c=results[key];u=totals[key]
            c['admitted']+=1;c['ambiguous']+=int(t.size>1)
            c['graph_savings_if_ambiguous']+=int(z['worst']<g['worst'] and t.size>1)
            for k in ('worst','fixed','first','balance','pair'):
                c[k+'_sum']+=z[k];c['graph_'+k+'_sum']+=g[k]
                if k!='worst':c[k+'_above']+=int(z[k]>z['worst'])
                if k!='fixed':u[k]+=Fraction(z['total' if k=='worst' else k+'_total'],len(t.X))
            folds[key][str((z['worst'],z['fixed']))]+=1
            p_ok=t.policy('physical') is not None if r==1 else None
            if r==1:
                r_ok=t.policy('register') is not None
                c['need_both_types']+=int(not p_ok and not r_ok)
            for label,delta in [('adapt',z['fixed']-z['worst']),('pair',z['pair']-z['worst']),('graph',g['worst']-z['worst'] if t.size>1 else 0)]:
                j=str(r)+'_'+label
                if delta>witness.get(j,{}).get('delta',0):
                    witness[j]=dict(x=x,steps=steps,delta=delta,exact=main_case(t,r,cert=True),graph=g)
        detail.update(json.dumps(cases,separators=(',',':'),sort_keys=True).encode()+b'\n')
    assert h.hexdigest()==CASES
    return dict(family=CASES,policy_digest=detail.hexdigest(),results=results,counts_worst_fixed=folds,
                sum_of_uniform_graph_means={k:{('optimal_expected' if j=='worst' else j):str(x) for j,x in v.items()} for k,v in totals.items()},witness=witness)

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path);a.add_argument('--threads',type=int);z=a.parse_args()
    start=P.now();answer=run()
    z.out.write_text(json.dumps(dict(route='exact finite synthetic provenance clarification only',source_sha=P.H(Path(__file__)),started=start,finished=P.now(),**answer),sort_keys=True,indent=1))
if __name__=='__main__':main()
