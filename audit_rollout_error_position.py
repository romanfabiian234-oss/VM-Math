"""Offline attribution of the first reference departure along a greedy rollout."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import CORE,batch,prepare


def matches(step,gold):
    o,l,r=step
    u,a,b=gold
    return o==u and ((l in a and r in b)or(u in (0,2)and l in b and r in a))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    words,_,data,ids=prepare(a.gsm,include_source_ids=True)
    held=data["enhanced"]["held"]
    outputs=[]
    for file in a.weights:
        net,v,c=load_checkpoint(file)
        if v!=words:
            raise ValueError("vocabulary changed")
        counts=Counter()
        for i in range(0,len(held),36):
            part=held[i:i+36]
            tok,p,m,*_=batch(part,np.arange(len(part)))
            o,left,right,pair=net(tok,p,m,LIMIT,with_cube=True)
            moves=pack(o,left,right)
            for k,(prog,(_,_,gold)) in enumerate(zip(moves,part,strict=True)):
                ref=len(gold)
                error=next((j for j in range(ref) if not matches(prog[j],gold[j])),None)
                stopped=next((j for j,x in enumerate(prog) if x[0]==4),LIMIT-1)
                # Single score fixed before reviewing results: degree of
                # indifference between two operators or two candidate pairs.
                risk=[]
                for j in range(stopped+1):
                    op=prog[j][0]
                    z=o[k,j].topk(2).values
                    margin=float(z[0]-z[1])
                    if op<4:
                        z=pair[k,j,op].flatten().topk(2).values
                        margin=min(margin,float(z[0]-z[1]))
                    risk.append(margin)
                suggested=int(np.argmin(risk))
                counts["rows"]+=1
                counts["suggests_later"]+=int(suggested>0)
                if error is None:
                    counts["trace_as_reference"]+=int(prog[ref][0]==4)
                    counts["only_late_stop_error"]+=int(prog[ref][0]!=4)
                    continue
                counts[f"first_departure_{min(error,3)}"]+=1
                if error>0:
                    counts["later_departures"]+=1
                    counts["later_uncertainty_locates_departure"]+=int(error==suggested)
                counts["all_uncertainty_locates_departure"]+=int(error==suggested)
                j=error
                op,li,ri=prog[j]
                g,ll,rr=gold[j]
                max_slots=CORE+j
                banks=pair[k,j,:,:max_slots,:max_slots].flatten(1)
                # Train-time references are inspected after model inference.
                all_good={(g,l,r) for l in ll for r in rr}
                if g in (0,2):all_good|={(g,r,l) for _,l,r in all_good}
                margin_based=banks-banks.amax(-1,keepdim=True)+o[k,j,:4,None]
                margin_based=margin_based.masked_fill(banks<=-9000,-1e8)
                if op<4:
                    margin_based[op,li*max_slots+ri]=-1e8
                    if op in (0,2):
                        margin_based[op,ri*max_slots+li]=-1e8
                z=int(margin_based.flatten().argmax())
                proposal=(z//max_slots**2,(z//max_slots)%max_slots,z%max_slots)
                counts[f"reference_alternative_at_departure_{'later' if j else 'first'}"]+=int(proposal in all_good)
        outputs.append(dict(seed=c["seed"],sha256=sha256(file.read_bytes()).hexdigest(),counts=counts))
    return dict(panel_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],
                separators=(",",":")).encode()).hexdigest(),results=outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2))
