"""Independent exhaustive paths establish joint outcomes on new correlated ledgers."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations,product
import json
from random import Random
import resource
from time import perf_counter
from narrative_ambiguity import Step
from narrative_pairs import paired,policy
from narrative_ask import tagged


def brute(steps,who):
    fs=[j for j,s in enumerate(steps) if s.role=="either"]
    bank={(i,j):[set() for _ in range(4)] for i,j in combinations(fs,2)}
    ans=set()
    for opts in product((0,1),repeat=len(fs)):
        choices=dict(zip(fs,opts))
        v={}
        for j,e in enumerate(steps):
            if e.role=="anchor":
                v[e.a]=e.value
            elif e.role=="observe":
                if v[e.a]!=e.value:
                    break
            else:
                a,b=(e.b,e.a) if choices[j] else (e.a,e.b)
                v[a]-=e.value
                if v[a]<0:
                    break
                v[b]+=e.value
        else:
            ans.add(v[who])
            for i,j in bank:
                bank[i,j][2*choices[i]+choices[j]].add(v[who])
    return tuple(sorted(ans)),{k:tuple(tuple(sorted(s)) for s in v) for k,v in bank.items()}


def run():
    total=Counter()
    times=Counter()
    for j in range(12460,12620):
        r=Random(j)
        a,b,c,d=names=tuple("abcd")
        s=[Step("anchor",p,Q(r.randrange(8,26)),"mass") for p in names]
        for i in range(8):
            a,b=r.sample(names,2)
            s.append(Step("either",a,Q(r.randrange(1,12)),"mass",b))
            if i==4 and j%4==0:
                s.append(Step("observe",r.choice(names),Q(r.randrange(1,30)),"mass"))
        q=r.choice(names)
        t=perf_counter()
        oracle,by=brute(s,q)
        times["brute"]+=perf_counter()-t
        t=perf_counter()
        z=paired(s,q)
        times["joint_masks"]+=perf_counter()-t
        total["state_visits"]+=z.visits
        total[z.status]+=1
        assert z.possible==oracle
        if z.status!="complete":
            continue
        s1=tagged(s,q)
        marg={i:(set(a),set(b)) for i,a,b in s1.options}
        for i,j,k in z.joint:
            assert k==by[i,j]
            total["verified_four_way_cells"]+=4
            for f,b in enumerate(k):
                over=marg[i][f//2]&marg[j][f%2]
                over-=set(b)
                if over:
                    total["independence_false_target_cells"]+=1
        opt=policy(z,"optimal")
        a,b=policy(z,"greedy"),policy(z,"last")
        assert opt[0]<=a[0] and opt[0]<=b[0]
        total["worst_unclarified"]+=len(z.possible)
        total["optimal_worst"]+=opt[0]
        total["greedy_worst"]+=a[0]
        total["last_worst"]+=b[0]
        total["strict_lookahead_win"]+=opt[0]<a[0]
    return {"counts":total,"times_s":times,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
