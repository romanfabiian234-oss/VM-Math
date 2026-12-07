"""Factual role evaluation with structural heldout and unknown assertion scope."""
from collections import Counter
import json
import resource
from time import perf_counter
from transfer_factor import FORMS,TRAIN,TEST,make,predict,train


def run():
    data=[make(s,list(TRAIN)[s%len(TRAIN)],training=True,
               scope=("bare","bare","bare","neg")[s%4]) for s in range(33001,33501)]
    train_wall=0.
    states={}
    for kind in FORMS:
        t=perf_counter()
        states[kind]=[train(data,seed,kind) for seed in (2,17,29)]
        train_wall+=perf_counter()-t
    entries={}
    for fam in TEST:
        e=Counter()
        for seed in range(88600,88700):
            c=make(seed,fam)
            for mode,models in states.items():
                for i,w in enumerate(models):
                    for suffix,gate in (("open",None),("0",0.),("1",1.)):
                        guess=predict(c,w,scope=gate is not None,gate=gate or 0.)
                        tag=f"{mode}.{i}.{suffix}"
                        e[tag+"_correct"]+=guess==c.sender
                        e[tag+"_wrong"]+=guess is not None and guess!=c.sender
                        e[tag+"_refused"]+=guess is None
        entries[fam]=e
    blocked={}
    for scope in ("neg","quote","hypo"):
        rows=Counter()
        for fam in TEST:
            for seed in range(69010,69040):
                c=make(seed,fam,scope=scope)
                for mode,models in states.items():
                    for i,w in enumerate(models):
                        for g in (0.,1.):
                            tag=f"{mode}.{i}.threshold{g}"
                            rows[tag+"_unsafe_emission"]+=predict(c,w,gate=g) is not None
                            rows[tag+"_proper_refusal"]+=predict(c,w,gate=g) is None
        blocked[scope]=rows
    return {"role_scores":entries,"assertion_scores":blocked,"models":states,
            "training_wall_s":train_wall,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
