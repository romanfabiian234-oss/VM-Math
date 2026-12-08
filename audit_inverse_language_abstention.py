"""Frozen language ranker diagnostic: abstention vs wrong relation vs vocabulary."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
import json
from pathlib import Path
from time import process_time

import torch

from inverse_language_experiment import candidate_matches, candidates, pack, signature
from train_value_support_verifier import atom
from vm_inverse_language_ranker import encode_row, load_ranker, rank_row


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,vocab,meta=load_ranker(a.weights);ds=json.loads(a.fixture.read_bytes())
    t=process_time();tot=Counter();by=defaultdict(Counter);margin=[]
    for d in ds:
        out=candidates(d,True)
        if out["status"]!="ok":continue
        p=pack(d,out,abstain=True);ne,_,_,_=encode_row(p,vocab)
        q=rank_row(model,vocab,p);i=max(range(len(q)-1),key=q.__getitem__)
        supported=d["status"]=="unique"
        gold=signature(d["equation"]) if supported else None
        ok=bool(supported and candidate_matches(d,out,out["candidates"][i],gold))
        accepts=q[i]>=q[-1]
        m=dict(n=1,provided=int(supported),language_tokens=len(ne),oov=ne.count(1),
               recognized_without_refusal=int(ok),rank_error_ignoring_abstain=int(supported and not ok),
               blocked_correct=int(ok and not accepts),refused=int(not accepts),chose_valid=int(ok and accepts),
               negative_accepted=int(not supported and accepts))
        tot.update(m);by[d["family"]].update(m)
        margin.append(dict(id=d["id"],margin=q[i]-q[-1],covered=supported,correct_if_forced=ok,
                           oov=m["oov"],tokens=m["language_tokens"]))
    row=dict(seed=meta["seed"],arm=meta["arm"],results=tot,groups=by,details=margin,cpu_seconds=process_time()-t)
    atom(a.out,row);print(json.dumps(tot))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    for k in ("fixture","weights","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
