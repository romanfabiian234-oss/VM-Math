"""Finite audit of guarded status, universal rewrites and counterexamples."""
from itertools import combinations,product
from collections import Counter,defaultdict
import d12xar_stage_obligation as C
Q=C.Q

def audit():
    out={};pair_count=0;unknown=[]
    for g,r in product(C.GOALS,C.PROFILES):
        args=dict(goal=g,profile=r)
        keys=[C.signature(p,**args)for p in Q.P]
        by=defaultdict(set)
        for p,k in zip(Q.P,keys):by[Q.algebra(p)].add(k)
        polys=Counter();first=Counter()
        comparison={}
        for p in Q.P:
            vals=tuple(C.evaluate(p,x,**args).value for x in C.witness_bank())
            h=C.signature(p,**args)
            if h in comparison and comparison[h]!=vals:raise ArithmeticError('unsound identity')
            comparison[h]=vals
        for i,j in combinations(range(len(Q.P)),2):
            p,q=Q.P[i],Q.P[j];status,w=C.compare(p,q,**args)
            if status=='different':
                a,b=(C.evaluate(a,w,**args).value for a in (p,q))
                if a==b:raise ArithmeticError('bad witness')
                first['domain'if a is None or b is None else'distinct_values']+=1
            elif status=='equal':
                if keys[i]!=keys[j]or w is not None:raise ArithmeticError('bad identity')
            else:unknown.append((g,r,i,j))
            polys[status]+=1
            if Q.algebra(p)==Q.algebra(q):polys['old_alias_'+status]+=1
            pair_count+=1
        out[g+':'+r]=dict(proved_blocks=len(comparison),separated_at_least=len(set(comparison.values())),
            split_old_blocks=sum(len(row)>1 for row in by.values()),
            splits=Counter(len(row)for row in by.values()),pairs=polys,first_separations=first)
    return dict(cases=out,pairs=pair_count,unknown=unknown)
if __name__=='__main__':
    import json
    print(json.dumps(audit(),sort_keys=True))

