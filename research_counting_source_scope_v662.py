"""Frozen scope screen on independent public roots outside bounded-polygon routing."""
import argparse
import itertools
import json
import math
from pathlib import Path

from experiment_queue import atomic
from research_polygon_goal_binding_v659 import scoped,broad


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    a=p.parse_args()
    source=json.loads(a.inputs.read_text())
    assert len({key for key,_ in source})==len(source)==5
    stats={}
    for key,s in source:
        stats[key]={"scoped_abstained":scoped(s)[0] is None,"global_abstained":broad(s)[0] is None}
    # Distinct count of residue pairs is 25, but the collision guarantee requires 26.
    classes=list(itertools.product(range(5),repeat=2))
    assert len({(x%5,y%5) for x,y in classes})==25
    for x,y in itertools.product(range(-6,7),repeat=2):
        guarantee=classes+[(x,y)]
        assert len({(u%5,v%5) for u,v in guarantee})==25<len(guarantee)
    # Distinct outcomes under cyclic rotations, for labeled seats, are not pairs under swapping.
    seen={min(p[i:]+p[:i] for i in range(len(p))) for p in itertools.permutations(range(8))}
    assert len(seen)==math.factorial(7)
    atomic(a.out,dict(route="frozen_natural_scope_abstention_audit_without_answer_exports",
        source_roots=len(source),scope_unmodeled_all=True,stats=stats,
        guarantee_threshold_is_not_number_of_classes=True))
if __name__=="__main__":
    main()
