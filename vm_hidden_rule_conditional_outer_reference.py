"""Exact offline labels for a second conditional over the hidden intermediate."""
from functools import lru_cache
import numpy as np
from audit_hidden_rule_induction_reference import grammar, evaluate_rule
from audit_neural_two_stage_conditional_feasibility import OUTER
from vm_hidden_rule_two_stage_reference import DOMAIN, position, catalog as previous


@lru_cache(maxsize=1)
def catalog():
    inner=np.asarray([[evaluate_rule(p,x) for x in DOMAIN] for _,p in grammar()],dtype=np.int8)
    extra=[]
    for p in OUTER:
        table=np.asarray([[evaluate_rule(p,(v,x[0],x[1])) for x in DOMAIN]
                          for v in range(-7,8)],dtype=np.int8)
        extra.append(table[inner+7,np.arange(len(DOMAIN))])
    baseline,_=previous()
    bank,ids=np.unique(np.concatenate((baseline,*extra),axis=0),axis=0,return_inverse=True)
    old=np.zeros(len(bank),dtype=bool);old[ids[:len(baseline)]]=True
    bank.flags.writeable=False;old.flags.writeable=False
    return bank,old


def classify(demos,query):
    bank,old=catalog()
    i=position(query)
    m=np.ones(len(bank),dtype=bool)
    for p,y in demos:
        if type(y) is not int or abs(y)>7:raise ValueError("nonfinite observation label")
        m&=bank[:,position(p)]==y
    vals=tuple(int(v) for v in np.unique(bank[m,i]))
    before=tuple(int(v) for v in np.unique(bank[m&old,i]))
    return dict(status="unique" if len(vals)==1 else "ambiguous" if vals else "contradictory",
                answer=vals[0] if len(vals)==1 else None,
                possible=vals, old_possible=before, compatible_behaviors=int(m.sum()),
                compatible_previous_behaviors=int((m&old).sum()))


def version_outputs(demos,query):
    return classify(demos,query)["possible"]
