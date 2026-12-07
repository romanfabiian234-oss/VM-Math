"""Compare a frozen grounded planner with unconditional training-set priors."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
import torch

from learned_trace_planner import Planner,split,measure


def modal(items,default):
    return items.most_common(1)[0][0] if items else default


def prior(train,held):
    ops=defaultdict(Counter)
    left=defaultdict(Counter)
    right=defaultdict(Counter)
    for _,_,t in train:
        for j,(o,a,b) in enumerate(t):
            ops[j][o]+=1
            left[j].update(a)
            right[j].update(b)
        ops[len(t)][4]+=1
    result=Counter(tasks=len(held))
    for _,n,t in held:
        hits=[]
        for j,(o,a,b) in enumerate(t):
            k=modal(ops[j],4)
            z=(k==o and modal(left[j],0) in a and modal(right[j],1) in b)
            hits.append(z)
        result["actions"]+=len(t)
        result["matched_actions"]+=sum(hits)
        result["first_right"]+=int(hits[0])
        result["full_and_stop"]+=int(all(hits) and modal(ops[len(t)],4)==4)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    v,panels,groups=split(a.data)
    with np.load(a.weights,allow_pickle=False) as w:
        if w["vocab"].tolist()!=v:
            raise ValueError("different tokenizer")
        net=Planner(len(v))
        net.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in w.files if k!="vocab"})
    print(json.dumps(dict(group_counts=groups,prior=prior(panels["train"],panels["structural_holdout"]),
                          learned=measure(net,panels["structural_holdout"])),indent=2))
