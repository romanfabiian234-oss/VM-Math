"""Measure native first-action changes after mapping reordered mentions back to source."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import MENTIONS
from neural_first_branch import pack
from neural_trace_corpus import mentions
from train_constant_planner import batch


PIN="06acbb4a102559eb82b701500948e25ed04fc4b9219e2307926da3cf3f3bab63"


def aligned(action,numbers_in_input,source_values):
    op,i,j=action
    if op==4: return (op,)
    def key(x):
        if x<len(numbers_in_input):
            return ("visible",source_values.index(numbers_in_input[x]))
        if x>=MENTIONS:
            return ("constant",x-MENTIONS)
        raise ValueError("invisible input position selected")
    l,r=key(i),key(j)
    if op in (0,2):
        l,r=sorted((l,r))
    return op,l,r


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=PIN: raise ValueError("panel differs from validated mechanical swap set")
    data=json.loads(raw)
    outputs={}
    for w in a.weights:
        net,v,c=load_checkpoint(w)
        dictionary={s:i for i,s in enumerate(v)}
        entries=[]
        numbers=[]
        for r in data:
            for k in ("original","permuted"):
                q=r[k]
                spans=mentions(q,words=True)
                entries.append(([Q,*[dictionary.get(t,UNK) for t in tokens(q)]],
                                [1+len(tokens(q[:loc[0]])) for loc,_ in spans],[]))
                numbers.append([n for _,n in spans])
        x,p,m,*_=batch(entries,np.arange(len(entries)))
        op,l,r=net(x,p,m,1)
        chosen=pack(op,l,r)
        probs=op[:,0].softmax(-1)
        counts=Counter();jensen=[]
        for i in range(0,len(chosen),2):
            u=aligned(chosen[i][0],numbers[i],numbers[i])
            v=aligned(chosen[i+1][0],numbers[i+1],numbers[i])
            counts["same_first_operator"]+=int(u[0]==v[0])
            counts["same_aligned_first_action"]+=int(u==v)
            if u[0]==v[0] and u[0]!=4:
                counts["same_arithmetic_operator_wrong_pair_alignment"]+=int(u!=v)
            p1,p2=probs[i],probs[i+1]
            mix=.5*(p1+p2)
            jensen.append(float(.5*((p1*(p1.log()-mix.log())).sum()+(p2*(p2.log()-mix.log())).sum())))
        outputs[w.name]=dict(counts=counts,median_operator_JSD=median(jensen),weights_sha256=sha256(w.read_bytes()).hexdigest())
    return dict(rows=len(data),panel_sha256=PIN,results=outputs,
                interpretation="invariance of predicted action, not agreement with the answer or semantic validation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("weights",type=Path,nargs=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
