"""Measure the TRAIN target mismatch caused by single-trace supervision."""
import argparse
from collections import Counter
from itertools import permutations,product
from research_gsm_role_margin_v416 import panels,atomic_json
from research_gsm_semantic_equiv_v441 import expression,run

def check(items):
    counts=Counter()
    for _,target,ns,answer in items:
        n=len(ns)
        gold=expression(target)
        counts["rows"]+=1
        groups=Counter()
        strictly=equiv=collisions=0
        for abc,uv in product(permutations(range(n),3),product(range(4),repeat=2)):
            candidate=abc+uv
            result=run(candidate,ns)
            if result is None:continue
            key=expression(candidate)
            groups[key]+=1
            a,b,c,u,v=candidate
            if u in (0,2):a,b=sorted((a,b))
            canon=(a,b,c,u,v)
            strictly+=canon==tuple(target)
            equiv+=key==gold
            if key!=gold:collisions+=result==answer
            elif result!=answer:raise ValueError("symbolic equality check contradicted")
        assert equiv>=strictly>=1
        counts["trace_positive_orientations"]+=strictly
        counts["equiv_positive_orientations"]+=equiv
        counts["rows_extra_legal_equivalent"]+=equiv>strictly
        counts["rows_false_answer_only_positive"]+=collisions>0
        counts["answer_collision_orientations"]+=collisions
        # A uniform *orientation* prior silently favors classes with more
        # enumerations. A uniform *semantic* prior does not.
        counts["rows_largest_class_includes_gold"]+=groups[gold]==max(groups.values())
        counts["rows_majority_orientation_gold"]+=max(groups,key=groups.get)==gold
        counts["legal_orientations"]+=sum(groups.values())
        counts["legal_symbolic_classes"]+=len(groups)
    return dict(counts)

def main():
    p=argparse.ArgumentParser()
    for x in ('train','test','out'):p.add_argument('--'+x,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    (T,D,H),v=panels(a.train,a.test)
    blocks=[check(k) for k in (T,D,H)]
    atomic_json(a.out,dict(route='trace_vs_equivalent_target_audit',by_split=dict(zip(('fit','development','diagnostic'),blocks))))
if __name__=='__main__':main()
