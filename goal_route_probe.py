"""Matched forced and adaptive backends on new mixed synthetic topologies."""
from collections import Counter
from random import Random
import json
import resource
from time import perf_counter
from goal_lazy import LazyGround, exact_auto, exact_budgeted
from proofwriter_owa import Atom, Rule, V, closure


def run(start):
    rows={}
    for n,query_n,reach in [(15,1,False),(31,6,False),(31,19,False),
                            (63,2,False),(63,2,True),(17,11,True)]:
        times=Counter()
        info=Counter()
        for seed in range(start,start+45):
            rnd=Random(seed)
            names=[f"x{j}" for j in range(n)]
            facts=[Atom("resident",(name,)) for name in names]
            facts += [Atom("r0",(name,),sign) for name,sign in
                      zip(names,[rnd.random()<.6 for _ in names])]
            rules=[]
            for level in range(8):
                for sign in (True,False):
                    rules.append(Rule((Atom(f"r{level}",(V,),sign),),
                                      Atom(f"r{level+1}",(V,),sign)))
            # Add a global rule in both groups; only some queries can reach it.
            final_global=Atom("cond",(names[-1],))
            rules.append(Rule((Atom("r8",(V,),True),),final_global))
            if reach:
                for name in rnd.sample(names,min(query_n,len(names))):
                    rules.append(Rule((final_global,),Atom("r8",(name,),True)))
            qs=tuple(Atom("r8",(a,),s)
                     for a in rnd.sample(names,query_n) for s in (True,False))
            funcs={"full":lambda:closure(tuple(facts),tuple(rules),extra=qs)&set(qs),
                   "lazy":lambda:LazyGround(tuple(facts),tuple(rules),qs).answer(qs)[0],
                   "auto":lambda:exact_auto(facts,rules,qs),
                   "budget":lambda:exact_budgeted(facts,rules,qs)}
            order=list(funcs)
            rnd.shuffle(order)
            hits={}
            for method in order:
                t=perf_counter()
                hits[method]=funcs[method]()
                times[method]+=perf_counter()-t
            assert hits["full"]==hits["lazy"]==hits["auto"][0]==hits["budget"][0]
            info["auto-"+hits["auto"][1]]+=1
            info["budget-"+hits["budget"][1]]+=1
            info["questions"]+=query_n
            info["conflicts"]+=sum(q in hits["full"] and
                                    Atom(q.pred,q.args,False) in hits["full"]
                                    for q in qs if q.pos)
        rows[f"{n}/{query_n}/{reach}"]={"counts":info,"seconds":times}
    return {"rows":rows,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    import sys
    print(json.dumps(run(int(sys.argv[1])),indent=2))
