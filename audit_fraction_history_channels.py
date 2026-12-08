"""Matched lexical-channel localization for the frozen fraction timeline model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from portable_optimizer import public_model
from train_fraction_focus import extend
from train_fraction_history import History,evaluate,VC
from train_fraction_word_router import ADD,SUB,words

EVENTS={
    ADD:(
        ("in the morning, <a> placed <q0> {u} into the supply. after a break, <a> placed <q1> more {u} into the same supply.",
         "shortly before lunch, <a> recorded <q0> {u}. later that afternoon, <a> put another <q1> {u} with what was already there."),
        ("how much {u} was put in across the two rounds?", "how much {u} is accounted for across the two times?")
    ),
    SUB:(
        ("in the morning, <a> had <q0> {u} in the supply. after a break, <a> removed <q1> {u} from the same supply.",
         "shortly before lunch, <a> recorded <q0> {u}. later that afternoon, <a> took away <q1> {u} from what was there."),
        ("how much {u} remained after the two rounds?", "what amount of {u} remained at the end?")
    ),
}


def panels():
    rng=np.random.default_rng(485300)
    sample=[(i%2,("feet","meters","cups","liters","pounds","gallons")[int(rng.integers(6))],
             ("","Show your reasoning.","Explain how you know.")[int(rng.integers(3))]) for i in range(768)]
    modes={}
    for story in range(2):
        for request in range(2):
            rows=[]
            for tag,unit,suffix in sample:
                ctx,q=EVENTS[tag]
                rows.append(extend((ctx[story].format(u=unit)+" <break> "+q[request].format(u=unit),tag,[0,1]),suffix))
            modes[f"story_{story}:question_{request}"]=rows
    return modes


def run(checkpoints):
    d=panels()
    out={}
    for path in checkpoints:
        s,m=public_model(path);router=History().eval();router.load_state_dict(s)
        data={}
        for k,rows in d.items():
            uid=[words(q[0]) for q in rows]
            data[k]=evaluate(router,rows)|dict(tokens=sum(map(len,uid)),oov=sum(sum(w not in VC for w in a) for a in uid))
        out[f'{m["seed"]}-{m["arm"]}']=data
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a.paths),indent=2,allow_nan=False))
