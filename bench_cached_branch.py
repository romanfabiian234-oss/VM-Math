"""Verify paths and benchmark gated rollout with reused neural encoding."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_question_sensitivity import source
from branch_fast_features import measured_proposals
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import encode_examples
from train_constant_planner import batch


def run(a):
    torch.set_num_threads(1)
    net,vocab,cfg=load_checkpoint(a.weights)
    with np.load(a.gate,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.weights.read_bytes()).hexdigest():
            raise ValueError("gate for the wrong model")
        mean,scale,w,b=(z[k].copy() for k in ("mean","scale","weight","bias"))
    gate=lambda x:((x-mean)/scale)@w+b>=meta["thresholds"]["25"]
    official=read(a.gsm,"test")
    normal=[dict(question=r["Body"]+" "+r["Question"]) for r in source(a.svamp)]
    checks={}
    for key,evidence in (("gsm",official[:256]),("svamp",normal[:256])):
        packed,_=encode_examples(evidence,vocab)
        counts=dict(rows=len(packed),all_changed=0,gated_changed=0,gated_proposals=0,max_numeric_delta=0.)
        for i in range(0,len(packed),32):
            x=[row[1] for row in packed[i:i+32]]
            for query in (None,gate):
                p,q,x1,y1,s1,t=measured_proposals(net,x,query,shared=False)
                w1,w2,x2,y2,s2,u=measured_proposals(net,x,query,shared=True)
                counts["max_numeric_delta"]=max(counts["max_numeric_delta"],float(np.max(np.abs(y1-y2))))
                diff=sum(u1!=u2 or u3!=u4 for u1,u2,u3,u4 in zip(p,w1,q,w2,strict=True))
                if not np.array_equal(t,u):
                    raise ValueError("changed gate decisions")
                name="all_changed" if query is None else "gated_changed"
                counts[name]+=diff
                if query is not None:
                    counts["gated_proposals"]+=int(t.sum())
        checks[key]=counts
    timing={}
    if not a.parity_only:
        x=[r[1] for r in encode_examples(official[:135],vocab)[0][:128]]
        modes=["greedy","all_split","all_shared","25_split","25_shared"]
        def trial(mode):
            t=perf_counter()
            for i in range(0,len(x),32):
                part=x[i:i+32]
                if mode=="greedy":
                    tok,p,v,*_=batch(part,np.arange(len(part)))
                    net(tok,p,v,LIMIT)
                else:
                    measured_proposals(net,part,gate if mode.startswith("25") else None,
                                       shared=mode.endswith("_shared"))
            return (perf_counter()-t)*1000/len(x)
        with torch.inference_mode():
            for k in modes:
                trial(k)
            d={k:[] for k in modes}
            for j in range(7):
                for k in modes[j%len(modes):]+modes[:j%len(modes)]:
                    d[k].append(trial(k))
            timing={k:{"median_ms_per_case":median(z),"samples":z} for k,z in d.items()}
    return dict(seed=cfg["seed"],checks=checks,timing=timing,threads=1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--gate",type=Path,required=True)
    p.add_argument("--parity-only",action="store_true")
    p.add_argument("weights",type=Path)
    print(json.dumps(run(p.parse_args()),indent=2))
