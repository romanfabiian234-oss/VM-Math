"""Bounded stress: names usually irrelevant, sometimes needed by a free variable."""
import json
import resource
from time import perf_counter
from goal_lazy import LazyGround
from proofwriter_owa import Atom, Rule, V, closure


def study():
    metrics={}
    for names in (8,32,64):
        for global_head in (False,True):
            sparse,full=0.,0.
            counters={"theories":0,"queries":0,"needed_ground_rules":0,"full_ground_rules":0}
            for seed in range(60):
                all_names=tuple(f"s{seed}n{i}" for i in range(names))
                rules=[]
                # Independent unary chains with randomized initial owner.
                facts=[Atom("p0",(a,)) for a in all_names]
                facts+=[Atom("active",(all_names[(seed*17)%names],))]
                for i in range(16):
                    rules.append(Rule((Atom(f"p{i}",(V,)),),Atom(f"p{i+1}",(V,))))
                if global_head:
                    rules.append(Rule((Atom("active",(V,)),Atom("p16",(V,))),
                                      Atom("ok",(all_names[-1],))))
                    goal=rules[-1].head
                else:
                    goal=Atom("p16",(all_names[-1],))
                negative=Atom(goal.pred,goal.args,False)
                goals=(goal,negative)
                def reference():
                    return closure(tuple(facts),tuple(rules),extra=goals) & set(goals)
                def scoped():
                    return LazyGround(tuple(facts),tuple(rules),goals).answer(goals)
                funcs=(reference,scoped) if seed % 2==0 else (scoped,reference)
                out={}
                for func in funcs:
                    t=perf_counter()
                    out[func.__name__]=func()
                    elapsed=perf_counter()-t
                    if func==scoped:
                        sparse+=elapsed
                    else:
                        full+=elapsed
                hits,_,needed=out["scoped"]
                assert hits==out["reference"]=={goal}
                counters["theories"]+=1
                counters["queries"]+=2
                counters["needed_ground_rules"]+=needed
                counters["full_ground_rules"]+=names*len(rules)
            metrics[f"{names}-{'coupled' if global_head else 'independent'}"]={
                **counters,"full_s":full,"lazy_s":sparse}
    return metrics


if __name__=="__main__":
    print(json.dumps({"results":study(),
                      "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
