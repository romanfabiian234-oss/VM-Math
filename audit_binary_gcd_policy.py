"""Diagnose the first selection failure on teacher trajectories, not solve GCD."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import torch

from portable_optimizer import public_model
from train_binary_gcd_policy import Policy,pack,pairs,teacher_trace
import numpy as np


@torch.inference_mode()
def diagnostic(model,width):
    rng=np.random.default_rng(423211+width)
    pairs(rng,width,160)  # Exactly the frozen pilot stream before sampling traces.
    trajectories=[teacher_trace(*map(int,row)) for row in pairs(rng,width,26)]
    states=[(a,b) for tr in trajectories for a,b,_ in tr]
    def predict(sequence):
        return torch.cat([model(chunk)[0].argmax(1) for chunk in sequence.split(512)]).tolist()
    seq,_,y=pack(states,width)
    fixed=predict(seq)
    trim={};by=defaultdict(list)
    widths=[max(1,a.bit_length(),b.bit_length()) for a,b in states]
    for i,n in enumerate(widths):
        by[n].append(i)
    for n, indices in by.items():
        ss,_,_=pack([states[i] for i in indices],n)
        trim.update(zip(indices,predict(ss)))
    errors=Counter();first_errors=Counter();leading=Counter();fixed_all=trim_all=diff=0
    pos=0
    for t in trajectories:
        first=None; altered=[]
        for j,(a,b,gold) in enumerate(t):
            i=pos+j
            if fixed[i]!=gold:
                errors[f'{gold}->{fixed[i]}']+=1
                leading[str(width-widths[i])]+=1
                if first is None:first=(j,gold,fixed[i])
            if int(trim[i])!=fixed[i]:diff+=1
            altered.append(int(trim[i])==gold)
        if first is None:fixed_all+=1
        else:
            step,gold,got=first
            first_errors[f'{gold}->{got}']+=1
        trim_all+=all(altered)
        pos+=len(t)
    return dict(n_traces=len(trajectories),steps=len(states),fixed_complete=fixed_all,trim_complete=trim_all,
        all_error_actions=errors,first_error_action=first_errors,errors_by_leading_zero_bits=leading,
        predictions_changed_by_trim=diff,
        trimmed_action_errors=sum(int(trim[i])!=int(y[i]) for i in range(len(y))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    out={}
    for path in a.weights:
        state,meta=public_model(path);m=Policy().eval();m.load_state_dict(state)
        out[f'{meta["seed"]}-{meta["arm"]}']={str(n):diagnostic(m,n) for n in (10,24,32,40)}
    print(json.dumps(out,indent=2,allow_nan=False))
