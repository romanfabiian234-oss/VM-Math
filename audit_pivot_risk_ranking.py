"""Causal pair adjudication on held original matrices, disjoint from all fitting sources."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from pivot_risk_data import cases
from pivot_risk_experiment import code_seal,proposal,source_seal
from pivot_risk_model import FEATURE_DIM,PivotRisk,FEATURES,select_ranked
from portable_optimizer import public_model
from train_value_support_verifier import atom


def held():
    # One original per designed family, varying dimensions. Fixed before
    # comparing any pairs, and not used for training or thresholds.
    choices=dict(signed_dense=5,scaled_rows=5,near_cancel=4,coprime_den=6,dependent=4,inconsistent=6)
    return [(i,f,r) for i,f,r in cases("held") if not i.endswith("/perm") and f in choices and len(r)==choices[f]]


def comparison(l,g):
    if l["completed"]!=g["completed"]:return (1 if l["completed"] else -1,"completion")
    if not l["completed"]:return (0,None)
    if l["peak_bits"]!=g["peak_bits"]:return (1 if l["peak_bits"]<g["peak_bits"] else -1,"width")
    if l["calls"]!=g["calls"]:return (1 if l["calls"]<g["calls"] else -1,"dispatches")
    return (0,None)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    if len(a.weights)!=4:raise ValueError("expect two seeds x two arms")
    m={};weights={}
    for p in a.weights:
        w,k=public_model(p);name=f'{k["seed"]}-{k["arm"]}'
        if k["code"]!=code_seal() or k["features"]!=FEATURE_DIM or name in m:raise ValueError("wrong state")
        nn=PivotRisk(FEATURE_DIM).eval();nn.load_state_dict(w);m[name]=nn
        weights[name]=sha256(p.read_bytes()).hexdigest()
    _,b,ar,*_=load_stack(a.stack,37)
    panel=held();result=[];hits=defaultdict(lambda:defaultdict(Counter))
    ui=FEATURES.index("pivot_unit");nh=FEATURES.index("pivot_num_height");dh=FEATURES.index("pivot_den_height")
    for k,f,mat in panel:
        z=proposal(mat,(b,ar));result.append(dict(id=k,family=f,**z))
        for g in z["frontiers"]:
            x=g["branches"]
            if len(x)<2:continue
            rows=np.asarray([i["row"] for i in x],dtype=np.int64)
            inp=np.asarray([i["features"] for i in x],dtype=np.float32)
            score={a:m0(torch.from_numpy(inp)).numpy() for a,m0 in m.items()}
            score["unit_first"]=2*inp[:,ui]-.01*rows
            score["height"]=-(inp[:,nh]+inp[:,dh])+.0002*inp[:,ui]-.000002*rows
            for step,(l,r) in enumerate(combinations(range(len(x)),2)):
                gold,family=comparison(x[l],x[r])
                if not gold:continue
                for n,s in score.items():
                    j=hits[n][family];j["n"]+=1
                    d=1 if s[l]>s[r] else -1 if s[l]<s[r] else 0
                    if not d:d=1 if rows[l]<rows[r] else -1
                    j["exact"]+=int(d==gold)
    atom(a.out,dict(seal=source_seal(panel),width=24,n=len(panel),weights=weights,results=hits,
         labeled_frontiers=result,cpu_seconds=process_time()-c))
    print(json.dumps(hits))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",required=True,type=Path);p.add_argument("--weights",required=True,nargs="+",type=Path)
    run(p.parse_args())
