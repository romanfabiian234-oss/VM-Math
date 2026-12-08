"""Exact finite labels for hidden two-stage rules: offline only."""
from functools import lru_cache
from itertools import product

import numpy as np

from audit_hidden_rule_induction_reference import evaluate_rule, grammar

DOMAIN = tuple(product(range(-2,3),repeat=3))
INDEX = {x:i for i,x in enumerate(DOMAIN)}


@lru_cache(maxsize=1)
def catalog():
    inner = np.asarray([[evaluate_rule(rule,x) for x in DOMAIN]
                        for _,rule in grammar()],dtype=np.int8)
    last = np.asarray([x[2] for x in DOMAIN],dtype=np.int8)
    lifted = np.concatenate((inner, inner+last, inner-last, last-inner),axis=0)
    if lifted.shape != (12096,125) or lifted.min() < -7 or lifted.max() > 7:
        raise ValueError("unexpected fixed two-stage universe")
    union, inverse = np.unique(lifted,axis=0,return_inverse=True)
    shallow = np.zeros(len(union),dtype=bool)
    shallow[inverse[:len(inner)]] = True
    union.flags.writeable=False
    shallow.flags.writeable=False
    return union, shallow


def position(x):
    if not isinstance(x,(tuple,list)) or len(x)!=3 or any(type(v) is not int or abs(v)>2 for v in x):
        raise ValueError("invalid fixed two-stage coordinate")
    return INDEX[tuple(x)]


def classify(demos,query):
    bank,shallow = catalog()
    q = position(query)
    mask = np.ones(len(bank),dtype=bool)
    for x,y in demos:
        if type(y) is not int or not -7<=y<=7:
            raise ValueError("invalid exact observation")
        mask &= bank[:,position(x)]==y
    possible = tuple(int(v) for v in np.unique(bank[mask,q]))
    shallow_possible = tuple(int(v) for v in np.unique(bank[mask&shallow,q]))
    status = "unique" if len(possible)==1 else "ambiguous" if possible else "contradictory"
    return dict(status=status,answer=possible[0] if status=="unique" else None,
                possible=possible,shallow_possible=shallow_possible,
                compatible_behaviors=int(mask.sum()),compatible_shallow_behaviors=int((mask&shallow).sum()))


def version_outputs(demos,query):
    return classify(demos,query)["possible"]
